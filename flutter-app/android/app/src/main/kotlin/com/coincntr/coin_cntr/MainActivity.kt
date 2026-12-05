package com.coincntr.coin_cntr

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import androidx.annotation.RequiresApi
import androidx.exifinterface.media.ExifInterface
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.io.ByteArrayInputStream
import java.nio.FloatBuffer

/**
 * Native inference module backing the `coin_infer` MethodChannel.
 *
 * Loads a single bundled `model.onnx` (dino-single, ViT-S/16) via ONNX Runtime and
 * runs it on the CPU (XNNPACK) or GPU (NNAPI delegate). Preprocessing matches the
 * training pipeline exactly: resize the crop to 160x160 bilinear, then apply the
 * ImageNet mean/std normalization, feeding a `[1,3,160,160]` float tensor.
 */
class MainActivity : FlutterActivity() {

    private val channelName = "coin_infer"
    private val modelName = "model.onnx"
    private val imgSize = 160

    private val env: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }
    private var session: OrtSession? = null
    private var inputName = "input"
    private var outputName = "logits"

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, channelName)
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "init" -> init(call.argument<String>("backend") ?: "cpu", result)
                    "infer" -> infer(call.argument<ByteArray>("bytes"), result)
                    "availableBackends" -> result.success(listOf("cpu", "gpu"))
                    "dispose" -> {
                        closeSession()
                        result.success(null)
                    }
                    else -> result.notImplemented()
                }
            }
    }

    // ------------------------------------------------------------------ init
    private fun init(backend: String, result: MethodChannel.Result) {
        try {
            closeSession()
            val opts = OrtSession.SessionOptions()
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            opts.setIntraOpNumThreads(4)

            val active: String = when (backend) {
                "gpu" -> {
                    // NNAPI delegate: lets the system route to the Adreno GPU/DSP where
                    // supported. Falls back to CPU for ops NNAPI can't handle.
                    try {
                        opts.addNnapi()
                        "npu"
                    } catch (e: Exception) {
                        // NNAPI unavailable (e.g. emulator) -> fall back to CPU.
                        opts.addXnnpack(emptyMap())
                        "cpu"
                    }
                }
                else -> {
                    // CPU via XNNPACK; fall back to the default CPU EP if unavailable.
                    try {
                        opts.addXnnpack(emptyMap())
                    } catch (e: Exception) {
                        // Default CPU execution provider is always available.
                    }
                    "cpu"
                }
            }

            val modelBytes = assets.open(modelName).use { it.readBytes() }
            session = env.createSession(modelBytes, opts)

            val s = session!!
            inputName = s.inputNames.first()
            outputName = s.outputNames.first()

            result.success(
                mapOf(
                    "ok" to true,
                    "backend" to active,
                    "input" to inputName,
                    "output" to outputName,
                    "inputSize" to imgSize,
                )
            )
        } catch (e: Exception) {
            result.error("init_failed", e.message ?: "init failed", null)
        }
    }

    // ----------------------------------------------------------------- infer
    @RequiresApi(Build.VERSION_CODES.JELLY_BEAN_MR1)
    private fun infer(bytes: ByteArray?, result: MethodChannel.Result) {
        val s = session
        if (s == null) {
            result.error("not_initialized", "Call init() before infer().", null)
            return
        }
        if (bytes == null) {
            result.error("bad_args", "No image bytes supplied.", null)
            return
        }

        var inputTensor: OnnxTensor? = null
        var ortResult: OrtSession.Result? = null
        try {
            val bitmap = decodeAndOrient(bytes)
            if (bitmap == null) {
                result.error("bad_image", "Could not decode the image.", null)
                return
            }

            val t0 = SystemClock.elapsedRealtimeNanos()
            val input = preprocess(bitmap)
            val t1 = SystemClock.elapsedRealtimeNanos()
            val preprocessMs = (t1 - t0) / 1_000_000.0

            inputTensor = OnnxTensor.createTensor(
                env, input, longArrayOf(1, 3, imgSize.toLong(), imgSize.toLong())
            )

            val t2 = SystemClock.elapsedRealtimeNanos()
            ortResult = s.run(mapOf(inputName to inputTensor))
            val t3 = SystemClock.elapsedRealtimeNanos()
            val inferMs = (t3 - t2) / 1_000_000.0

            // Output is a [1, 8] float tensor.
            val value = ortResult.get(0).value
            val logits = (value as Array<FloatArray>)[0]
            val argmax = logits.indices.maxByOrNull { logits[it] } ?: -1

            result.success(
                mapOf(
                    "index" to argmax,
                    "logits" to logits.toList(),
                    "inferMs" to inferMs,
                    "preprocessMs" to preprocessMs,
                    "totalMs" to (inferMs + preprocessMs),
                )
            )
        } catch (e: Exception) {
            result.error("infer_failed", e.message ?: "inference failed", null)
        } finally {
            ortResult?.close()
            inputTensor?.close()
        }
    }

    // -------------------------------------------------------------- helpers
    private fun closeSession() {
        session?.close()
        session = null
    }

    /** Decode an image and apply EXIF orientation so camera photos are upright. */
    private fun decodeAndOrient(bytes: ByteArray): Bitmap? {
        var bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: return null
        try {
            val exif = ExifInterface(ByteArrayInputStream(bytes))
            val orientation = exif.getAttributeInt(
                ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL
            )
            val matrix = Matrix()
            when (orientation) {
                ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
                ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
                ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
                ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
                ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
                ExifInterface.ORIENTATION_TRANSPOSE -> {
                    matrix.postRotate(90f); matrix.postScale(-1f, 1f)
                }
                ExifInterface.ORIENTATION_TRANSVERSE -> {
                    matrix.postRotate(270f); matrix.postScale(-1f, 1f)
                }
            }
            if (!matrix.isIdentity) {
                bmp = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, matrix, true)
            }
        } catch (e: Exception) {
            // No/undecodable EXIF -> use the image as-is.
        }
        return bmp
    }

    /**
     * Resize to 160x160 bilinear and apply ImageNet normalization, producing a
     * CHW `[3,160,160]` float buffer that matches the training transform
     * (Resize((160,160), BILINEAR) -> ToTensor -> Normalize(mean, std)).
     */
    private fun preprocess(bitmap: Bitmap): FloatBuffer {
        val scaled = Bitmap.createScaledBitmap(bitmap, imgSize, imgSize, true)
        val n = imgSize * imgSize
        val pixels = IntArray(n)
        scaled.getPixels(pixels, 0, imgSize, 0, 0, imgSize, imgSize)

        val mean = floatArrayOf(0.485f, 0.456f, 0.406f)
        val std = floatArrayOf(0.229f, 0.224f, 0.225f)
        val out = FloatArray(3 * n)
        for (i in 0 until n) {
            val p = pixels[i]
            val r = ((p shr 16) and 0xFF) / 255.0f
            val g = ((p shr 8) and 0xFF) / 255.0f
            val b = (p and 0xFF) / 255.0f
            out[i] = (r - mean[0]) / std[0]
            out[n + i] = (g - mean[1]) / std[1]
            out[2 * n + i] = (b - mean[2]) / std[2]
        }
        if (scaled != bitmap) scaled.recycle()
        return FloatBuffer.wrap(out)
    }
}
