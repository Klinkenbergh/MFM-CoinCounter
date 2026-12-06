import 'package:flutter_test/flutter_test.dart';

import 'package:coin_cntr/inference.dart';
import 'package:coin_cntr/main.dart';

void main() {
  group('coinName', () {
    test('maps the model class indices to readable labels', () {
      expect(coinName(0), '1 ct');
      expect(coinName(1), '2 ct');
      expect(coinName(2), '5 ct');
      expect(coinName(3), '10 ct');
      expect(coinName(4), '20 ct');
      expect(coinName(5), '50 ct');
      expect(coinName(6), '1 €');
      expect(coinName(7), '2 €');
    });
  });

  group('InferenceResult.fromMap', () {
    test('parses the native result map', () {
      final r = InferenceResult.fromMap(const <Object?, Object?>{
        'index': 6,
        'logits': <Object?>[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 0.0],
        'inferMs': 12.3,
        'preprocessMs': 4.5,
        'totalMs': 16.8,
      });

      expect(r.index, 6);
      expect(r.logits, hasLength(8));
      expect(r.inferMs, 12.3);
      expect(r.preprocessMs, 4.5);
      expect(r.totalMs, 16.8);
    });
  });

  group('ModelInfo.fromMap', () {
    test('parses the native model metadata map', () {
      final m = ModelInfo.fromMap(const <Object?, Object?>{
        'id': 'dino-single-s-dyn512-e10-r3',
        'name': 's-dynamic',
        'backbone': 'dinov3-vits16',
        'valAcc': 0.884,
        'preprocess': 'aspect_pad',
        'inputSize': 512,
        'training': <Object?, Object?>{
          'img_size': 160,
          'max_img_size': 512,
          'dynamic_img_size': true,
          'synthetic_ratio': 3.0,
          'epochs': 10,
          'training_set': <Object?>['datasets/euro-coins-dataset'],
          'n_real': 6785,
          'n_synthetic': 20355,
        },
      });

      expect(m.id, 'dino-single-s-dyn512-e10-r3');
      expect(m.name, 's-dynamic');
      expect(m.backbone, 'dinov3-vits16');
      expect(m.valAcc, 0.884);
      expect(m.preprocess, 'aspect_pad');
      expect(m.inputSize, 512);
      expect(m.training['dynamic_img_size'], isTrue);
      expect(m.training['epochs'], 10);
      expect(m.training['n_real'], 6785);
      expect(m.training['n_synthetic'], 20355);
    });
  });
}
