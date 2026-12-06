import 'package:flutter/services.dart';

/// Result of a single on-device inference.
class InferenceResult {
  const InferenceResult({
    required this.index,
    required this.logits,
    required this.inferMs,
    required this.preprocessMs,
    required this.totalMs,
  });

  /// Index into [kCoinValues] of the predicted denomination.
  final int index;

  /// Raw logits (one per class), length 8.
  final List<double> logits;

  /// Time spent in the ONNX Runtime `run()` call (ms).
  final double inferMs;

  /// Time spent resizing + normalizing the crop (ms).
  final double preprocessMs;

  /// Total end-to-end time (ms).
  final double totalMs;

  factory InferenceResult.fromMap(Map<Object?, Object?> m) {
    return InferenceResult(
      index: (m['index'] as num).toInt(),
      logits: (m['logits'] as List<Object?>)
          .map((e) => (e as num).toDouble())
          .toList(),
      inferMs: (m['inferMs'] as num).toDouble(),
      preprocessMs: (m['preprocessMs'] as num).toDouble(),
      totalMs: (m['totalMs'] as num).toDouble(),
    );
  }
}

/// Metadata for a single bundled model (from `models/models.json`).
class ModelInfo {
  const ModelInfo({
    required this.id,
    required this.name,
    required this.backbone,
    required this.valAcc,
    required this.preprocess,
    required this.inputSize,
    required this.training,
  });

  final String id;
  final String name;
  final String backbone;
  final double valAcc;

  /// `"squash"` or `"aspect_pad"` — which preprocessing the model was trained
  /// with (the native module picks the matching path).
  final String preprocess;

  /// The model's fixed input size (pixels, square).
  final int inputSize;

  /// Raw training metadata (sizing params, synthetic ratio, epochs, ...).
  final Map<String, Object?> training;

  factory ModelInfo.fromMap(Map<Object?, Object?> m) {
    return ModelInfo(
      id: m['id'] as String,
      name: m['name'] as String,
      backbone: (m['backbone'] ?? '') as String,
      valAcc: (m['valAcc'] as num).toDouble(),
      preprocess: (m['preprocess'] ?? 'squash') as String,
      inputSize: (m['inputSize'] as num).toInt(),
      training: ((m['training'] as Map<Object?, Object?>?) ?? const {})
          .cast<String, Object?>(),
    );
  }
}

/// Thin wrapper over the `coin_infer` MethodChannel.
///
/// The heavy lifting (model load, preprocessing, inference) runs in the native
/// Kotlin module; this class only marshals data across the channel.
class CoinInference {
  static const MethodChannel _channel = MethodChannel('coin_infer');

  /// Backends the native module can expose.
  /// `"cpu"` = XNNPACK, `"gpu"` = NNAPI delegate.
  Future<List<String>> availableBackends() async {
    final list =
        await _channel.invokeMethod<List<Object?>>('availableBackends');
    return (list ?? const []).cast<String>();
  }

  /// The bundled models (metadata only, from `models/models.json`).
  Future<List<ModelInfo>> availableModels() async {
    final list = await _channel.invokeMethod<List<Object?>>('availableModels');
    return (list ?? const [])
        .map((e) => ModelInfo.fromMap((e as Map).cast<Object?, Object?>()))
        .toList();
  }

  /// Load the selected model with the requested backend. Returns session info.
  ///
  /// [model] is a model id; when null the native module uses its default.
  Future<Map<Object?, Object?>> init({
    required String backend,
    String? model,
  }) async {
    final res = await _channel.invokeMethod<Map<Object?, Object?>>(
      'init',
      {'backend': backend, 'model': ?model},
    );
    return res ?? const {};
  }

  /// Run inference on raw image bytes (JPEG/PNG). Returns the prediction.
  Future<InferenceResult> infer(Uint8List bytes) async {
    final res = await _channel
        .invokeMethod<Map<Object?, Object?>>('infer', {'bytes': bytes});
    return InferenceResult.fromMap(res ?? const {});
  }

  /// Release the native session.
  Future<void> dispose() async {
    await _channel.invokeMethod<void>('dispose');
  }
}
