// Basic widget smoke test for the coin classifier UI.
//
// The native `coin_infer` MethodChannel is mocked here (no device needed), so
// the test only verifies the Flutter UI wires up and renders the init status.

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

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
              'id': 'dino-single-s-dyn512-e10-r3',
              'name': 's-dynamic',
              'backbone': 'dinov3-vits16',
              'valAcc': 0.95,
              'preprocess': 'aspect_pad',
              'inputSize': 512,
              'training': <Object?, Object?>{
                'img_size': 160,
                'max_img_size': 512,
                'epochs': 10,
                'synthetic_enabled': true,
                'synthetic_ratio': 3.0,
                'dynamic_img_size': true,
                'dataset': 'unified',
                'training_set': <Object?>[
                  'datasets/euro-coins-dataset',
                  'datasets/custom-coin-ds',
                  'datasets/euro-coin-detection-tfngl',
                ],
                'n_real': 6785,
                'n_synthetic': 20355,
              },
            },
          ];
        case 'init':
          return <Object?, Object?>{
            'ok': true,
            'backend': 'cpu',
            'model': 'dino-single-s-dyn512-e10-r3',
            'input': 'input',
            'output': 'logits',
            'inputSize': 512,
            'preprocess': 'aspect_pad',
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

  testWidgets('model section collapses on header tap', (WidgetTester tester) async {
    await tester.pumpWidget(const CoinClassifierApp());
    await tester.pumpAndSettle();

    // A model chip with this label (the stats card shows the name too, so match
    // the ChoiceChip specifically).
    Finder chip(String label) => find.widgetWithText(ChoiceChip, label);

    // The model chip is visible while the section is open.
    expect(chip('s-dynamic'), findsOneWidget);

    // Tap the "Model" header -> the chip disappears.
    await tester.tap(find.text('Model'));
    await tester.pumpAndSettle();
    expect(chip('s-dynamic'), findsNothing);

    // Tap again -> the chip comes back.
    await tester.tap(find.text('Model'));
    await tester.pumpAndSettle();
    expect(chip('s-dynamic'), findsOneWidget);
  });

  testWidgets('model stats section collapses on header tap', (WidgetTester tester) async {
    await tester.pumpWidget(const CoinClassifierApp());
    await tester.pumpAndSettle();

    expect(find.text('Model stats'), findsOneWidget);
    expect(find.textContaining('val'), findsOneWidget);

    await tester.tap(find.text('Model stats'));
    await tester.pumpAndSettle();
    expect(find.textContaining('val'), findsNothing);

    await tester.tap(find.text('Model stats'));
    await tester.pumpAndSettle();
    expect(find.textContaining('val'), findsWidgets);
  });
}
