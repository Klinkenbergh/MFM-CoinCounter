// On-device integration test.
//
// Runs the real native ONNX Runtime module (MethodChannel `coin_infer`) and
// classifies a set of bundled single-coin crops. For each shipped model it checks
// that the on-device prediction matches the reference prediction computed in
// Python (ONNX Runtime on the host), which verifies the app's per-model
// preprocessing + inference pipeline is correct end-to-end.
//
// Run with:
//   flutter test integration_test/inference_test.dart -d <device>

import 'dart:convert';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

import 'package:coin_cntr/inference.dart';

const List<String> kCoinValues = ['1', '2', '5', '10', '20', '50', '100', '200'];

// Which manifest field holds the Python ONNX reference for each model id.
// `reference_primary` = the app's primary dynamic-size model; `reference_static`
// = the static comparison model.
const Map<String, String> kReferenceField = {
  'dino-single-s-dyn512-e10-r3': 'reference_primary',
  'dino-single-s-s256-e5-r3': 'reference_static',
};

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  test('on-device inference matches the Python reference', () async {
    final inference = CoinInference();

    final models = await inference.availableModels();
    expect(models, isNotEmpty);

    // Read the manifest + images bundled in assets.
    final manifestJson =
        await rootBundle.loadString('assets/test/manifest.json');
    final manifest =
        (jsonDecode(manifestJson) as List).cast<Map<String, dynamic>>();
    expect(manifest, isNotEmpty);

    for (final model in models) {
      final refField = kReferenceField[model.id] ?? 'reference';

      // Load the model on the CPU backend.
      final info = await inference.init(backend: 'cpu', model: model.id);
      expect(info['ok'], isTrue);
      final active = info['backend'];
      // ignore: avoid_print
      print(
        '[integration] model=${model.id} backend active: $active '
        'inputSize=${info['inputSize']} preprocess=${info['preprocess']}',
      );

      for (final entry in manifest) {
        final fileName = entry['file'] as String;
        final expectedClass = entry[refField] as int;
        final truthClass = entry['class'] as int;

        final data = await rootBundle.load('assets/test/$fileName');
        final result = await inference.infer(data.buffer.asUint8List());

        // ignore: avoid_print
        print(
          '[integration] ${model.id}/$fileName: '
          'predicted=${kCoinValues[result.index]} '
          'truth=${kCoinValues[truthClass]} '
          'inferMs=${result.inferMs.toStringAsFixed(1)} '
          'totalMs=${result.totalMs.toStringAsFixed(1)}',
        );

        // Parity with the Python ONNX reference.
        expect(result.index, expectedClass,
            reason: '${model.id}/$fileName: on-device prediction differs '
                'from the Python reference');
      }
    }

    await inference.dispose();
  });
}
