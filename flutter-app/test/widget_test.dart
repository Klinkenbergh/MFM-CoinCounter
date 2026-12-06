// Basic widget smoke test for the coin classifier UI.
//
// The native `coin_infer` MethodChannel is mocked here (no device needed), so
// the test only verifies the Flutter UI wires up and renders the init status.

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:coin_cntr/main.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const channel = MethodChannel('coin_infer');

  setUp(() {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, (call) async {
      switch (call.method) {
        case 'availableBackends':
          return <Object?>['cpu', 'gpu'];
        case 'availableModels':
          return <Object?>[
            <Object?, Object?>{
              'id': 'base',
              'name': 'DINOv3-S (deployed)',
              'backbone': 'dinov3-vits16',
              'valAcc': 0.95,
              'preprocess': 'squash',
              'inputSize': 160,
              'training': <Object?, Object?>{
                'img_size': 160,
                'epochs': 10,
                'synthetic_enabled': false,
                'synthetic_ratio': 0.0,
                'dynamic_img_size': false,
              },
            },
          ];
        case 'init':
          return <Object?, Object?>{
            'ok': true,
            'backend': 'cpu',
            'model': 'base',
            'input': 'input',
            'output': 'logits',
            'inputSize': 160,
            'preprocess': 'squash',
          };
        case 'infer':
          return <Object?, Object?>{
            'index': 0,
            'logits': <Object?>[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            'inferMs': 1.0,
            'preprocessMs': 2.0,
            'totalMs': 3.0,
          };
        case 'dispose':
          return null;
        default:
          return null;
      }
    });
  });

  tearDown(() {
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, null);
  });

  testWidgets('renders and reports init status', (WidgetTester tester) async {
    await tester.pumpWidget(const CoinClassifierApp());
    await tester.pumpAndSettle();

    expect(find.text('Coin Classifier'), findsOneWidget);
    expect(find.text('Take a photo or pick a coin crop'), findsOneWidget);
    expect(find.textContaining('Model ready on'), findsOneWidget);
  });
}
