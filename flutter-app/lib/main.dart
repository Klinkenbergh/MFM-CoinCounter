import 'dart:math' as math;
import 'dart:typed_data';

import 'package:material_ui/material_ui.dart';
import 'package:image_picker/image_picker.dart';

import 'inference.dart';

/// Denomination labels in the same order as the model's output classes.
/// 100/200 are cents -> shown as 1 € / 2 €.
const List<String> kCoinValues = ['1', '2', '5', '10', '20', '50', '100', '200'];

String coinName(int index) {
  final v = int.parse(kCoinValues[index]);
  return v < 100 ? '$v ct' : '${v ~/ 100} €';
}

void main() {
  runApp(const CoinClassifierApp());
}

class CoinClassifierApp extends StatelessWidget {
  const CoinClassifierApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Coin Classifier',
      theme: ThemeData(
        colorSchemeSeed: Colors.indigo,
        useMaterial3: true,
      ),
      home: const HomePage(),
    );
  }
}

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  final CoinInference _inference = CoinInference();
  final ImagePicker _picker = ImagePicker();

  List<String> _backends = ['cpu'];
  String _backend = 'cpu';
  List<ModelInfo> _models = [];
  String _model = '';
  String? _status;
  bool _busy = false;

  Uint8List? _imageBytes;
  InferenceResult? _result;

  @override
  void initState() {
    super.initState();
    _startup();
  }

  Future<void> _startup() async {
    try {
      final backends = await _inference.availableBackends();
      final models = await _inference.availableModels();
      final modelId = models.isNotEmpty ? models.first.id : null;
      final info = await _inference.init(backend: 'cpu', model: modelId);
      if (!mounted) return;
      setState(() {
        _backends = backends;
        _backend = backends.contains('cpu') ? 'cpu' : backends.first;
        _models = models;
        _model = modelId ?? '';
        _status = 'Model ready on ${_backendLabel(info['backend'])}';
      });
    } catch (e) {
      if (!mounted) return;
      setState(() => _status = 'Init failed: $e');
    }
  }

  ModelInfo? get _activeModel {
    if (_models.isEmpty) return null;
    return _models.firstWhere((m) => m.id == _model, orElse: () => _models.first);
  }

  String _modelName() {
    final m = _activeModel;
    return m == null ? '…' : m.name;
  }

  String _backendLabel(Object? backend) =>
      backend == 'npu' ? 'GPU (NNAPI)' : 'CPU (XNNPACK)';

  Future<void> _selectBackend(String backend) async {
    setState(() {
      _backend = backend;
      _status = 'Loading $backend…';
    });
    try {
      final info = await _inference.init(backend: backend, model: _model);
      if (!mounted) return;
      setState(() {
        _status = 'Model ready on ${_backendLabel(info['backend'])}';
      });
    } catch (e) {
      if (!mounted) return;
      setState(() => _status = 'Init failed: $e');
    }
  }

  Future<void> _selectModel(String model) async {
    setState(() {
      _model = model;
      _status = 'Loading ${_modelName()}…';
    });
    try {
      final info = await _inference.init(backend: _backend, model: model);
      if (!mounted) return;
      setState(() {
        _status = '${_modelName()} ready on ${_backendLabel(info['backend'])}';
      });
    } catch (e) {
      if (!mounted) return;
      setState(() => _status = 'Init failed: $e');
    }
  }

  Future<void> _pick(ImageSource source) async {
    final XFile? file = await _picker.pickImage(
      source: source,
      imageQuality: 90,
    );
    if (file == null) return;
    final bytes = await file.readAsBytes();
    await _run(bytes);
  }

  Future<void> _run(Uint8List bytes) async {
    setState(() {
      _busy = true;
      _imageBytes = bytes;
      _result = null;
    });
    try {
      final res = await _inference.infer(bytes);
      if (!mounted) return;
      setState(() => _result = res);
    } catch (e) {
      if (!mounted) return;
      setState(() => _status = 'Inference failed: $e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Coin Classifier')),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            _modelSelector(),
            const SizedBox(height: 16),
            _backendSelector(),
            const SizedBox(height: 16),
            _modelInfoCard(),
            const SizedBox(height: 16),
            _imageArea(),
            const SizedBox(height: 16),
            _buttons(),
            const SizedBox(height: 16),
            _resultCard(),
          ],
        ),
      ),
    );
  }

  Widget _modelSelector() {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        const Text('Model', style: TextStyle(fontWeight: FontWeight.bold)),
        const SizedBox(height: 8),
        if (_models.isEmpty)
          const Text('Loading models…')
        else
          Wrap(
            spacing: 8,
            children: _models.map((m) {
              return ChoiceChip(
                label: Text(m.name),
                selected: _model == m.id,
                onSelected: (_) => _selectModel(m.id),
              );
            }).toList(),
          ),
      ],
    );
  }

  Widget _modelInfoCard() {
    final m = _activeModel;
    if (m == null) return const SizedBox.shrink();
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(m.name, style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 4),
            Text(
              '${m.backbone} · ${m.inputSize}px · '
              '${(m.valAcc * 100).toStringAsFixed(1)}% val',
              style: Theme.of(context).textTheme.bodySmall,
            ),
            Text(
              'preprocess: ${m.preprocess}',
              style: Theme.of(context).textTheme.bodySmall,
            ),
            const SizedBox(height: 4),
            Text(
              _trainingSummary(m.training),
              style: Theme.of(context).textTheme.bodySmall,
            ),
          ],
        ),
      ),
    );
  }

  String _trainingSummary(Map<String, Object?> t) {
    final dynamicSize = t['dynamic_img_size'] == true;
    final maxSize = t['max_img_size'];
    final sizing = dynamicSize
        ? 'dynamic ${t['img_size']}–${maxSize ?? '?'}'
        : 'fixed ${t['img_size']}';
    final synth = (t['synthetic_enabled'] == true)
        ? ', syn ${t['synthetic_ratio']}'
        : '';
    return '$sizing$synth · ${t['epochs'] ?? '?'} epochs · '
        'lr ${t['lr'] ?? '?'}';
  }

  Widget _backendSelector() {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        const Text('Backend', style: TextStyle(fontWeight: FontWeight.bold)),
        const SizedBox(height: 8),
        Wrap(
          spacing: 8,
          children: _backends.map((b) {
            final label = b == 'gpu' ? 'GPU (NNAPI)' : 'CPU (XNNPACK)';
            return ChoiceChip(
              label: Text(label),
              selected: _backend == b,
              onSelected: (_) => _selectBackend(b),
            );
          }).toList(),
        ),
        if (_status != null) ...[
          const SizedBox(height: 8),
          Text(_status!, style: Theme.of(context).textTheme.bodySmall),
        ],
      ],
    );
  }

  Widget _imageArea() {
    if (_imageBytes == null) {
      return Container(
        height: 200,
        decoration: BoxDecoration(
          color: Theme.of(context).colorScheme.surfaceContainerHighest,
          borderRadius: BorderRadius.circular(12),
        ),
        alignment: Alignment.center,
        child: const Text('Take a photo or pick a coin crop'),
      );
    }
    return ClipRRect(
      borderRadius: BorderRadius.circular(12),
      child: Image.memory(_imageBytes!, height: 200, fit: BoxFit.contain),
    );
  }

  Widget _buttons() {
    return Row(
      children: [
        Expanded(
          child: FilledButton.icon(
            onPressed: _busy ? null : () => _pick(ImageSource.camera),
            icon: const Icon(Icons.photo_camera),
            label: const Text('Photo'),
          ),
        ),
        const SizedBox(width: 12),
        Expanded(
          child: OutlinedButton.icon(
            onPressed: _busy ? null : () => _pick(ImageSource.gallery),
            icon: const Icon(Icons.photo_library),
            label: const Text('Gallery'),
          ),
        ),
      ],
    );
  }

  Widget _resultCard() {
    final r = _result;
    if (r == null) {
      if (_busy) {
        return const Center(child: CircularProgressIndicator());
      }
      return const SizedBox.shrink();
    }
    final conf = _softmax(r.logits, r.index);
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Text(
                  coinName(r.index),
                  style: Theme.of(context).textTheme.headlineMedium,
                ),
                const SizedBox(width: 12),
                Text(
                  '${(conf * 100).toStringAsFixed(1)}%',
                  style: Theme.of(context).textTheme.titleMedium,
                ),
              ],
            ),
            const SizedBox(height: 8),
            _latencyRow('inference', r.inferMs),
            _latencyRow('preprocess', r.preprocessMs),
            _latencyRow('total', r.totalMs),
          ],
        ),
      ),
    );
  }

  Widget _latencyRow(String label, double ms) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 2),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Text(label),
          Text('${ms.toStringAsFixed(1)} ms',
              style: const TextStyle(fontWeight: FontWeight.w600)),
        ],
      ),
    );
  }

  double _softmax(List<double> logits, int index) {
    final m = logits.reduce(math.max);
    final exps = logits.map((x) => math.exp(x - m)).toList();
    final sum = exps.reduce((a, b) => a + b);
    return exps[index] / sum;
  }

  @override
  void dispose() {
    _inference.dispose();
    super.dispose();
  }
}
