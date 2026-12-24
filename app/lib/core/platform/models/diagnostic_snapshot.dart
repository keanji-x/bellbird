/// The report is opaque, ready to preview and copy. Only the native verdict
/// determines the localized summary. Unknown verdicts never become UI text.
enum SelfCheckVerdict {
  healthy('HEALTHY'),
  subgraphAnomaly('SUBGRAPH_ANOMALY'),
  streamBoundaryArtifact('STREAM_BOUNDARY_ARTIFACT'),
  anchorContaminated('ANCHOR_CONTAMINATED'),
  slowOrFallback('SLOW_OR_FALLBACK'),
  engineNotReady('ENGINE_NOT_READY'),
  incomplete('INCOMPLETE'),
  pcmAnomaly('PCM_ANOMALY'),
  synthesisFailed('SYNTHESIS_FAILED'),
  anchorFailed('ANCHOR_FAILED');

  const SelfCheckVerdict(this.code);
  final String code;
}

enum DiagnosticInitState {
  unknown('UNKNOWN'),
  loading('LOADING'),
  missing('MISSING'),
  invalidModel('INVALID_MODEL'),
  openFailed('OPEN_FAILED'),
  stageFailed('STAGE_FAILED'),
  ready('READY'),
  deferred('DEFERRED');

  const DiagnosticInitState(this.code);
  final String code;

  static DiagnosticInitState fromWire(Object? raw) =>
      DiagnosticInitState.values.where((v) => v.code == raw).firstOrNull ??
      DiagnosticInitState.unknown;
}

enum NativeTraceState {
  available('AVAILABLE'),
  noTrace('NO_TRACE'),
  truncated('TRUNCATED'),
  invalid('INVALID'),
  timeout('TIMEOUT'),
  unsupported('UNSUPPORTED');

  const NativeTraceState(this.code);
  final String code;

  static NativeTraceState fromWire(Object? raw) =>
      NativeTraceState.values.where((v) => v.code == raw).firstOrNull ??
      NativeTraceState.noTrace;
}

class DiagnosticSnapshot {
  const DiagnosticSnapshot(
    this.report, {
    this.verdict,
    this.initState = DiagnosticInitState.unknown,
    this.traceState = NativeTraceState.noTrace,
  });

  final String report;
  final SelfCheckVerdict? verdict;
  final DiagnosticInitState initState;
  final NativeTraceState traceState;

  static DiagnosticSnapshot? fromMap(Map<Object?, Object?>? data) {
    final report = data?['report'];
    if (report is! String || report.isEmpty) return null;
    final code = data?['verdict'];
    final verdict = SelfCheckVerdict.values
        .where((v) => v.code == code)
        .firstOrNull;
    return DiagnosticSnapshot(
      report,
      verdict: verdict,
      initState: DiagnosticInitState.fromWire(data?['initState']),
      traceState: NativeTraceState.fromWire(data?['traceState']),
    );
  }
}

/// Only a fresh, explicit check can return an export capability.
typedef SelfCheckResult = ({DiagnosticSnapshot snapshot, String? exportId});
