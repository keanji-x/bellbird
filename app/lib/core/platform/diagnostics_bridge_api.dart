import 'dart:async';

import 'package:flutter/services.dart';

import 'models/diagnostic_snapshot.dart';
import 'models/model_benchmark.dart';
import 'bellbird_channels.dart';

/// Diagnostics report, self-check, and model benchmark bridge.
abstract class DiagnosticsBridgeApi {
  Future<DiagnosticSnapshot?> getDiagnosticSnapshot();
  Future<SelfCheckResult?> runSelfCheck();
  Future<bool?> exportSelfCheck(String runId);
  Future<bool?> exportDiagnosticsReport(String report);
  Future<void> discardSelfCheck(String runId);
  Future<ModelBenchmarkRunResult> runModelBenchmark();
  Future<Map<String, ModelBenchmarkRecord>> getModelBenchmarks();
}

/// Android [MethodChannel] implementation of [DiagnosticsBridgeApi].
class AndroidDiagnosticsBridge implements DiagnosticsBridgeApi {
  const AndroidDiagnosticsBridge({
    this._channel = const MethodChannel(BellbirdChannels.tts),
  });

  final MethodChannel _channel;

  @override
  Future<DiagnosticSnapshot?> getDiagnosticSnapshot() async {
    final data = await _channel.invokeMapMethod<Object?, Object?>(
      'getDiagnosticSnapshot',
    );
    return DiagnosticSnapshot.fromMap(data);
  }

  @override
  Future<SelfCheckResult?> runSelfCheck() async {
    final data = await _channel.invokeMapMethod<Object?, Object?>('runSelfCheck');
    final snapshot = DiagnosticSnapshot.fromMap(data);
    if (snapshot == null) return null;
    final id = data?['exportId'];
    return (snapshot: snapshot, exportId: id is String ? id : null);
  }

  @override
  Future<bool?> exportSelfCheck(String runId) =>
      _channel.invokeMethod<bool>('exportSelfCheck', runId);

  @override
  Future<bool?> exportDiagnosticsReport(String report) =>
      _channel.invokeMethod<bool>('exportDiagnosticsReport', report);

  @override
  Future<void> discardSelfCheck(String runId) async {
    try {
      await _channel.invokeMethod<void>('discardSelfCheck', runId);
    } on Exception {
      // Activity teardown also drops the in-memory clip.
    }
  }

  @override
  Future<ModelBenchmarkRunResult> runModelBenchmark() async {
    try {
      final raw = await _channel.invokeMapMethod<Object?, Object?>(
        'runModelBenchmark',
      );
      return ModelBenchmarkRunResult.fromMap(raw);
    } on Exception {
      return const ModelBenchmarkRunResult(ok: false, code: 'CHANNEL_ERROR');
    }
  }

  @override
  Future<Map<String, ModelBenchmarkRecord>> getModelBenchmarks() async {
    try {
      final raw = await _channel.invokeMapMethod<Object?, Object?>(
        'getModelBenchmarks',
      );
      if (raw == null || raw.isEmpty) return const {};
      final parsed = <String, ModelBenchmarkRecord>{};
      for (final entry in raw.entries) {
        final record = ModelBenchmarkRecord.tryFromMap(entry.value);
        if (record != null) {
          parsed[record.modelKey] = record;
        }
      }
      return parsed;
    } on Exception {
      return const {};
    }
  }
}
