package com.coincntr.coin_cntr

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import androidx.annotation.RequiresApi
import androidx.exifinterface.media.ExifInterface
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.io.ByteArrayInputStream
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.roundToInt
import org.json.JSONArray
import org.json.JSONObject

/**
 * Native inference module backing the `coin_infer` MethodChannel.
 *
 * Loads a bundled ONNX model (under `assets/models/<id>/model.onnx`, selected by
 * the `models/models.json` registry) via ONNX Runtime and runs it on the CPU
 * (XNNPACK) or GPU (NNAPI delegate). Each model declares its own **fixed** input
 * size and preprocessing mode (see `models/models.json`):
 *
 * * `squash`     — resize the crop to `size x size` bilinear (the old fixed-size
 *   runs). Training used a plain square `Resize`, distorting the aspect ratio.
 * * `aspect_pad` — scale so the longer side = `size`, center, then edge-pad the
 *   shorter side by replicating border pixels (the aspect-preserving runs).
 *
 * Both paths then apply the ImageNet mean/std normalization and feed a
 * `[1,3,size,size]` float tensor.
 */
class MainActivity : FlutterActivity() {

    private val channelName = "coin_infer"
    private val registryPath = "models/models.json"

    private val env: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }
    private var session: OrtSession? = null
    private var inputName = "input"
    private var outputName = "logits"

    // Results from a background inference thread are posted back to the main
    // thread so the Flutter UI can keep animating (e.g. the loading spinner).
    private val mainHandler = Handler(Looper.getMainLooper())

    // Active model state (set on init).
    private var activeInputSize = 512
    private var activePreprocess = "aspect_pad"

    // Model registry (parsed from models/models.json).
    private var models: List<ModelSpec> = emptyList()
    private var defaultModel = "dino-single-s-dyn512-e10-r3"

    /**
     * Recursively convert a raw [org.json.JSONObject] value into a value the
     * Flutter [MethodChannel] standard codec can encode (plain maps / lists /
     * primitives). The registry's ``training`` object may contain nested arrays
     * (e.g. ``training_set``), which would otherwise arrive as a [JSONArray]
     * that the codec rejects.
     */
    private fun Any?.toCodecValue(): Any? = when (this) {
        is JSONObject -> keys().asSequence().toList().associateWith { opt(it).toCodecValue() }
        is JSONArray -> (0 until length()).map { opt(it).toCodecValue() }
        JSONObject.NULL -> null
        else -> this
    }

    /** A single shipped model's metadata from the registry. */
    private data class ModelSpec(
        val id: String,
        val name: String,
        val asset: String,
        val backbone: String,
        val valAcc: Double,
        val preprocess: String,
        val inputSize: Int,
        val training: Map<String, Any?>,
    )

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, channelName)
            .setMethodCallHandler { call, result ->
                when (call.method) {
                    "init" -> init(
                        call.argument<String>("backend") ?: "cpu",
                        call.argument<String>("model"),
                        result,
                    )
                    "infer" -> infer(call.argument<ByteArray>("bytes"), result)
                    "availableBackends" -> result.success(listOf("cpu", "gpu"))
                    "availableModels" -> result.success(availableModels())
                    "dispose" -> {
                        closeSession()
                        result.success(null)
                    }
                    else -> result.notImplemented()
                }
            }
    }

    // ---------------------------------------------------------- model registry
    private fun loadRegistry() {
        if (models.isNotEmpty()) return
        val text = assets.open(registryPath).use { it.readBytes().toString(Charsets.UTF_8) }
        val root = JSONObject(text)
        defaultModel = root.optString("default_model", "dino-single-s-dyn512-e10-r3")
        val arr = root.optJSONArray("models") ?: JSONArray()
        models = (0 until arr.length()).map { i ->
            val o = arr.getJSONObject(i)
            val training = o.optJSONObject("training")?.let { t ->
                t.keys().asSequence().toList().associateWith { t.opt(it).toCodecValue() }
            } ?: emptyMap()
            ModelSpec(
                id = o.getString("id"),
                name = o.getString("name"),
                asset = o.getString("asset"),
                backbone = o.optString("backbone", ""),
                valAcc = o.optDouble("val_acc", 0.0),
                preprocess = o.optString("preprocess", "squash"),
                inputSize = o.optInt("input_size", 160),
                training = training,
            )
        }
    }

    private fun availableModels(): List<Map<String, Any?>> {
        loadRegistry()
        return models.map { m ->
            mapOf(
                "id" to m.id,
                "name" to m.name,
                "backbone" to m.backbone,
                "valAcc" to m.valAcc,
                "preprocess" to m.preprocess,
                "inputSize" to m.inputSize,
                "training" to m.training,
            )
        }
    }

    // ------------------------------------------------------------------ init
    private fun init(backend: String, modelId: String?, result: MethodChannel.Result) {
        try {
            loadRegistry()
            val spec = models.firstOrNull { it.id == modelId } ?: models.firstOrNull { it.id == defaultModel }
                ?: error("No model configured")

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

            val modelBytes = assets.open(spec.asset).use { it.readBytes() }
            session = env.createSession(modelBytes, opts)

            val s = session!!
            inputName = s.inputNames.first()
            outputName = s.outputNames.first()
            activeInputSize = spec.inputSize
            activePreprocess = spec.preprocess

            result.success(
                mapOf(
                    "ok" to true,
                    "backend" to active,
                    "model" to spec.id,
                    "input" to inputName,
                    "output" to outputName,
                    "inputSize" to activeInputSize,
                    "preprocess" to activePreprocess,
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

        // Run the (CPU-bound) inference off the platform thread so the Flutter UI
        // stays responsive; post the result back on the main thread.
        Thread {
            var inputTensor: OnnxTensor? = null
            var ortResult: OrtSession.Result? = null
            try {
                val bitmap = decodeAndOrient(bytes)
                if (bitmap == null) {
                    postError(result, "bad_image", "Could not decode the image.", null)
                    return@Thread
                }

                val t0 = SystemClock.elapsedRealtimeNanos()
                val input = preprocess(bitmap)
                val t1 = SystemClock.elapsedRealtimeNanos()
                val preprocessMs = (t1 - t0) / 1_000_000.0

                inputTensor = OnnxTensor.createTensor(
                    env, input, longArrayOf(1, 3, activeInputSize.toLong(), activeInputSize.toLong())
                )

                val t2 = SystemClock.elapsedRealtimeNanos()
                ortResult = s.run(mapOf(inputName to inputTensor))
                val t3 = SystemClock.elapsedRealtimeNanos()
                val inferMs = (t3 - t2) / 1_000_000.0

                // Output is a [1, 8] float tensor.
                val value = ortResult.get(0).value
                val logits = (value as Array<FloatArray>)[0]
                val argmax = logits.indices.maxByOrNull { logits[it] } ?: -1

                postResult(
                    result,
                    mapOf(
                        "index" to argmax,
                        "logits" to logits.toList(),
                        "inferMs" to inferMs,
                        "preprocessMs" to preprocessMs,
                        "totalMs" to (inferMs + preprocessMs),
                    )
                )
            } catch (e: Exception) {
                postError(result, "infer_failed", e.message ?: "inference failed", null)
            } finally {
                ortResult?.close()
                inputTensor?.close()
            }
        }.start()
    }

    /** Deliver a successful result on the main thread (from a background thread). */
    private fun postResult(result: MethodChannel.Result, value: Map<String, Any?>) {
        mainHandler.post { result.success(value) }
    }

    /** Deliver an error on the main thread (from a background thread). */
    private fun postError(result: MethodChannel.Result, code: String, msg: String?, detail: Any?) {
        mainHandler.post { result.error(code, msg, detail) }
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
     * Preprocess a crop into a CHW `[3, size, size]` float buffer, matching the
     * active model's training transform (either squash or aspect_pad), then apply
     * ImageNet normalization.
     */
    private fun preprocess(bitmap: Bitmap): FloatBuffer {
        val size = activeInputSize
        return if (activePreprocess == "aspect_pad") {
            preprocessAspectPad(bitmap, size)
        } else {
            preprocessSquash(bitmap, size)
        }
    }

    /** Squashing square resize: `Resize((size, size), BILINEAR)` (distorts aspect). */
    private fun preprocessSquash(bitmap: Bitmap, size: Int): FloatBuffer {
        val scaled = Bitmap.createScaledBitmap(bitmap, size, size, true)
        val n = size * size
        val pixels = IntArray(n)
        scaled.getPixels(pixels, 0, size, 0, 0, size, size)
        if (scaled != bitmap) scaled.recycle()
        return normalize(pixels, size)
    }

    /**
     * Aspect-preserving + edge-pad: scale so the longer side = `size`, center the
     * result, then replicate border pixels to fill the shorter side. Matches
     * `resize_pad_to_tensor` in the training pipeline.
     */
    private fun preprocessAspectPad(bitmap: Bitmap, size: Int): FloatBuffer {
        val w = bitmap.width
        val h = bitmap.height
        val scale = size.toFloat() / max(w, h)
        val nw = max(1, (w * scale).roundToInt())
        val nh = max(1, (h * scale).roundToInt())
        val scaled = Bitmap.createScaledBitmap(bitmap, nw, nh, true)
        val src = IntArray(nw * nh)
        scaled.getPixels(src, 0, nw, 0, 0, nw, nh)
        if (scaled != bitmap) scaled.recycle()

        val left = (size - nw) / 2
        val top = (size - nh) / 2
        val out = IntArray(size * size)
        for (y in 0 until size) {
            val sy = (y - top).coerceIn(0, nh - 1)
            for (x in 0 until size) {
                val sx = (x - left).coerceIn(0, nw - 1)
                out[y * size + x] = src[sy * nw + sx]
            }
        }
        return normalize(out, size)
    }

    /** Apply the ImageNet mean/std normalization to a flat pixel buffer. */
    private fun normalize(pixels: IntArray, size: Int): FloatBuffer {
        val n = size * size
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
        return FloatBuffer.wrap(out)
    }
}
