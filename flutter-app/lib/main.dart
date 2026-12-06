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

/// A titled, collapsible section. Tapping the header toggles the body.
///
/// When [card] is true the whole section (header + body) is rendered inside a
/// [Card]; otherwise it is a bare header + body column.
class _CollapsibleSection extends StatefulWidget {
  const _CollapsibleSection({
    required this.title,
    required this.child,
    this.card = false,
  });

  final String title;
  final Widget child;
  final bool card;

  @override
  State<_CollapsibleSection> createState() => _CollapsibleSectionState();
}

class _CollapsibleSectionState extends State<_CollapsibleSection> {
  bool _open = true;

  @override
  Widget build(BuildContext context) {
    final header = InkWell(
      onTap: () => setState(() => _open = !_open),
      borderRadius: BorderRadius.circular(8),
      child: Padding(
        padding: widget.card
            ? const EdgeInsets.all(16)
            : const EdgeInsets.symmetric(vertical: 4),
        child: Row(
          children: [
            Expanded(
              child: Text(
                widget.title,
                style: const TextStyle(fontWeight: FontWeight.bold),
              ),
            ),
            AnimatedRotation(
              turns: _open ? 0.5 : 0,
              duration: const Duration(milliseconds: 200),
              child: const Icon(Icons.expand_more),
            ),
          ],
        ),
      ),
    );

    final body = _open
        ? Padding(
            padding: widget.card
                ? const EdgeInsets.fromLTRB(16, 0, 16, 16)
                : const EdgeInsets.only(top: 8),
            child: widget.child,
          )
        : const SizedBox.shrink();

    final column = Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [header, body],
    );

    if (widget.card) {
      return Card(clipBehavior: Clip.antiAlias, child: column);
    }
    return column;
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
      // SafeArea keeps the scrollable content clear of the system navigation bar
      // (home/back buttons) and display cutouts, even when everything is expanded.
      body: SafeArea(
        top: false,
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(16),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              _CollapsibleSection(title: 'Model', child: _modelSelector()),
              const SizedBox(height: 12),
              _CollapsibleSection(title: 'Backend', child: _backendSelector()),
              const SizedBox(height: 12),
              _modelInfoCard(),
              const SizedBox(height: 12),
              _imageArea(),
              const SizedBox(height: 12),
              _buttons(),
              const SizedBox(height: 12),
              _resultCard(),
            ],
          ),
        ),
      ),
    );
  }

  Widget _modelSelector() {
    if (_models.isEmpty) return const Text('Loading models…');
    return Wrap(
      spacing: 8,
      children: _models.map((m) {
        return ChoiceChip(
          label: Text(m.name),
          selected: _model == m.id,
          onSelected: (_) => _selectModel(m.id),
        );
      }).toList(),
    );
  }

  Widget _modelInfoCard() {
    final m = _activeModel;
    if (m == null) return const SizedBox.shrink();
    return _CollapsibleSection(
      title: 'Model stats',
      card: true,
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
          const SizedBox(height: 8),
          Text(
            _trainingSummary(m.training),
            style: Theme.of(context).textTheme.bodySmall,
          ),
          const SizedBox(height: 4),
          Text(
            _trainingExamplesText(m.training),
            style: Theme.of(context).textTheme.bodySmall,
          ),
        ],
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

  String _trainingExamplesText(Map<String, Object?> t) {
    final nReal = t['n_real'];
    final nSynth = t['n_synthetic'];
    final set = t['training_set'];

    String? counts;
    if (nReal is num) {
      counts = nSynth is num && nSynth > 0
          ? '${_fmtCount(nReal)} real · ${_fmtCount(nSynth)} synthetic/epoch'
          : '${_fmtCount(nReal)} real';
    }

    String? dataset;
    if (set is List) {
      dataset = set.cast<String>().join(', ');
    } else if (set is String) {
      dataset = set;
    }

    final datasetText = dataset == null ? null : 'set: $dataset';
    final parts = <String>[
      ?counts,
      ?datasetText,
    ];
    return parts.isEmpty ? '' : parts.join('\n');
  }

  String _fmtCount(num v) {
    final n = v.toInt();
    if (n >= 1000) {
      return '${(n / 1000).toStringAsFixed(1)}k';
    }
    return '$n';
  }

  Widget _backendSelector() {
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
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
    // Show a loading indicator over the results box while inference runs, so the
    // app gives feedback instead of appearing frozen.
    if (_busy) {
      return Card(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            children: [
              const CircularProgressIndicator(),
              const SizedBox(height: 12),
              const Text('Classifying…'),
            ],
          ),
        ),
      );
    }

    final r = _result;
    if (r == null) return const SizedBox.shrink();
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
