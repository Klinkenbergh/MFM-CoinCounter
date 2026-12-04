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

  /// Load the model with the requested backend. Returns the session info map.
  Future<Map<Object?, Object?>> init(String backend) async {
    final res = await _channel
        .invokeMethod<Map<Object?, Object?>>('init', {'backend': backend});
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
