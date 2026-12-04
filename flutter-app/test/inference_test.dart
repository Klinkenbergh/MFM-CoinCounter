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
}
