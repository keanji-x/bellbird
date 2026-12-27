import 'dart:convert';
import 'dart:io';

import 'package:bellbird/features/models/model_catalog.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';

Map<String, dynamic> _validCatalogMap() => {
  'schemaVersion': 1,
  'updatedAt': '2026-12-20',
  'models': [
    {
      'id': 'voxcpm2',
      'name': 'VoxCPM2 2.0B',
      'sizeBytes': 1685774336,
      'capabilities': ['tts', 'voice_clone'],
      'status': 'available',
      'targets': {
        'v79': {
          'version': 'model-v4',
          'fileName': 'bellbird-voxcpm2-v79.bbpack',
          'sizeBytes': 1685774336,
          'sha256':
              'cba17ceac5c3a0e6d9d0f3f90f18df2f1917576ae0933adf88df1e002340bba3',
          'minAppVersionCode': 1,
          'cnPath': 'releases/model-v4/bellbird-voxcpm2-v79.bbpack',
          'intlUrl':
              'https://github.com/keanji-x/bellbird/releases/download/model-v4/bellbird-voxcpm2-v79.bbpack',
        },
      },
    },
  ],
};

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('site/models.json and app/assets/models.json are byte-identical', () {
    final siteBytes = File('../site/models.json').readAsBytesSync();
    final assetBytes = File('assets/models.json').readAsBytesSync();
    expect(assetBytes, equals(siteBytes));
  });

  test('parses real assets/models.json from disk and rootBundle', () async {
    final rawDisk = File('assets/models.json').readAsStringSync();
    final rawBundle = await rootBundle.loadString('assets/models.json');
    expect(rawBundle, equals(rawDisk));

    final catalog = ModelCatalog.tryParseJson(rawBundle);
    expect(catalog, isNotNull);
    expect(catalog!.schemaVersion, 1);
    expect(catalog.updatedAt, matches(RegExp(r'^\d{4}-\d{2}-\d{2}$')));
    expect(catalog.models, hasLength(3));

    final vox = catalog.models[0];
    expect(vox.id, 'voxcpm2');
    expect(vox.name, 'VoxCPM2 2.0B');
    expect(vox.sizeBytes, greaterThan(0));
    expect(vox.status, ModelCatalogStatus.available);
    expect(vox.capabilities, [ModelCapability.tts, ModelCapability.voiceClone]);
    expect(vox.languages, hasLength(30));
    expect(vox.languages, containsAll(['zh', 'en', 'th', 'es', 'ar', 'he', 'my', 'km', 'lo']));
    expect(vox.targets.keys, containsAll(['v73', 'v75', 'v79', 'v81', 'v85']));
    expect(
      vox.targets['v79']!.fileName,
      'bellbird-voxcpm2-v79.bbpack',
    );
    expect(vox.targets['v79']!.sizeBytes, greaterThan(0));
    expect(vox.targets['v79']!.minAppVersionCode, greaterThanOrEqualTo(40099));
    expect(vox.targets['v79']!.cnPath, isNotEmpty);
    expect(vox.targets['v79']!.intlUrl, startsWith('https://huggingface.co/xiejiann/bellbird/'));
    expect(vox.targets['v79']!.sha256, matches(RegExp(r'^[0-9a-f]{64}$')));
    expect(vox.targets['v75']!.fileName, 'bellbird-voxcpm2-v75.bbpack');
    expect(vox.targets['v75']!.sizeBytes, greaterThan(0));

    final ming = catalog.models[1];
    expect(ming.id, 'ming_dense');
    expect(ming.name, 'Ming 3.0 TTS 0.5B');
    expect(ming.sizeBytes, greaterThan(0));
    expect(ming.status, ModelCatalogStatus.available);
    expect(ming.capabilities, [ModelCapability.tts]);
    expect(ming.languages, ['zh', 'en', 'de', 'es', 'fr', 'ko', 'ja']);
    expect(ming.languages, isNot(contains('th')));
    expect(ming.targets.keys, containsAll(['v73', 'v75', 'v79', 'v81', 'v85', 'litert_npu']));
    expect(ming.targets['v79']!.fileName, 'bellbird-ming-v79.bbpack');
    expect(ming.targets['v79']!.sizeBytes, greaterThan(0));
    expect(ming.targets['v79']!.minAppVersionCode, 40099);
    expect(ming.targets['v79']!.cnPath, isNotEmpty);
    expect(ming.targets['v79']!.intlUrl, startsWith('https://huggingface.co/xiejiann/bellbird/'));
    expect(ming.targets['v79']!.sha256, matches(RegExp(r'^[0-9a-f]{64}$')));

    final music = catalog.models[2];
    expect(music.id, 'music_gen');
    expect(music.name, 'ACE Music V1 Flash');
    expect(music.sizeBytes, greaterThan(0));
    expect(music.status, ModelCatalogStatus.available);
    expect(music.capabilities, [ModelCapability.musicGeneration]);
    expect(music.languages, isEmpty);
    expect(music.targets.keys, containsAll(['v79', 'v81', 'v85']));
    expect(music.targets['v79']!.fileName, 'bellbird-ace-v79.bbpack');
    expect(music.targets['v79']!.sizeBytes, greaterThan(0));
    expect(music.targets['v79']!.minAppVersionCode, 50099);
    expect(music.targets['v79']!.cnPath, isNotEmpty);
    expect(
      music.targets['v79']!.intlUrl,
      startsWith('https://huggingface.co/xiejiann/bellbird/'),
    );
    expect(music.targets['v79']!.sha256, matches(RegExp(r'^[0-9a-f]{64}$')));
  });

  test('validates optional model languages field strictly', () {
    final valid = _validCatalogMap();
    (valid['models'] as List).first['languages'] = ['zh', 'en', 'fil'];
    expect(
      ModelCatalog.tryParseJson(jsonEncode(valid))!.models.first.languages,
      ['zh', 'en', 'fil'],
    );

    for (final bad in [
      [],
      ['zh', 'zh'],
      ['EN'],
      ['zh-CN'],
      ['a'],
      ['abcd'],
      [123],
      'zh',
    ]) {
      final map = _validCatalogMap();
      (map['models'] as List).first['languages'] = bad;
      expect(
        ModelCatalog.tryParseJson(jsonEncode(map)),
        isNull,
        reason: 'languages=$bad',
      );
    }
  });

  test('maps unknown capabilities to ModelCapability.unknown', () {
    final map = _validCatalogMap();
    (map['models'] as List).first['capabilities'] = ['tts', 'future_cap'];
    final parsed = ModelCatalog.tryParseJson(jsonEncode(map));
    expect(parsed, isNotNull);
    expect(parsed!.models.first.capabilities, [
      ModelCapability.tts,
      ModelCapability.unknown,
    ]);
  });

  test('allows empty sha256 only when both cnPath and intlUrl are empty', () {
    final placeholder = _validCatalogMap();
    final pTarget =
        ((placeholder['models'] as List).first['targets'] as Map)['v79'] as Map;
    pTarget['sha256'] = '';
    pTarget['cnPath'] = '';
    pTarget['intlUrl'] = '';
    expect(ModelCatalog.tryParseJson(jsonEncode(placeholder)), isNotNull);

    final withCnPath = _validCatalogMap();
    final cnTarget =
        ((withCnPath['models'] as List).first['targets'] as Map)['v79'] as Map;
    cnTarget['sha256'] = '';
    cnTarget['intlUrl'] = '';
    expect(ModelCatalog.tryParseJson(jsonEncode(withCnPath)), isNull);

    final withIntlUrl = _validCatalogMap();
    final intlTarget =
        ((withIntlUrl['models'] as List).first['targets'] as Map)['v79'] as Map;
    intlTarget['sha256'] = '';
    intlTarget['cnPath'] = '';
    expect(ModelCatalog.tryParseJson(jsonEncode(withIntlUrl)), isNull);
  });

  test('accepts modelscope.cn and huggingface.co Bellbird intlUrls and rejects modelscope.ai', () {
    for (final url in [
      'https://modelscope.cn/models/KeanjiX/bellbird/resolve/master/foo.bbpack',
      'https://www.modelscope.cn/models/KeanjiX/bellbird/resolve/master/foo.bbpack',
      'https://huggingface.co/xiejiann/bellbird/resolve/main/foo.bbpack',
      'https://www.huggingface.co/xiejiann/bellbird/resolve/main/foo.bbpack',
      'https://huggingface.co/api/resolve-cache/models/xiejiann/bellbird/fe12e3b8/models.json',
      'https://keanji-x.github.io/bellbird/models.json',
    ]) {
      final map = _validCatalogMap();
      final target =
          ((map['models'] as List).first['targets'] as Map)['v79'] as Map;
      target['intlUrl'] = url;
      expect(ModelCatalog.tryParseJson(jsonEncode(map)), isNotNull, reason: url);
    }
    for (final rejected in [
      'https://modelscope.ai/models/KeanjiX/bellbird/resolve/master/foo.bbpack',
      'https://huggingface.co/other-user/bellbird/resolve/main/foo.bbpack',
      'https://huggingface.co/api/resolve-cache/models/other-user/bellbird/abc/models.json',
    ]) {
      final map = _validCatalogMap();
      final target =
          ((map['models'] as List).first['targets'] as Map)['v79'] as Map;
      target['intlUrl'] = rejected;
      expect(ModelCatalog.tryParseJson(jsonEncode(map)), isNull, reason: rejected);
    }
  });

  test('rejects invalid JSON, schemaVersion, empty models, and bad status', () {
    expect(ModelCatalog.tryParseJson('{not-json'), isNull);
    expect(ModelCatalog.tryParseJson('[]'), isNull);

    final badSchema = _validCatalogMap()..['schemaVersion'] = 2;
    expect(ModelCatalog.tryParseJson(jsonEncode(badSchema)), isNull);

    final doubleSchema = _validCatalogMap()..['schemaVersion'] = 1.0;
    expect(ModelCatalog.tryParseJson(jsonEncode(doubleSchema)), isNull);

    final doubleSize = _validCatalogMap();
    (doubleSize['models'] as List).first['sizeBytes'] = 1.5;
    expect(ModelCatalog.tryParseJson(jsonEncode(doubleSize)), isNull);

    final oversized = ' ' * 262145;
    expect(ModelCatalog.tryParseJson(oversized), isNull);
    expect(ModelCatalog.tryParseJson(''), isNull);

    final emptyModels = _validCatalogMap()..['models'] = [];
    expect(ModelCatalog.tryParseJson(jsonEncode(emptyModels)), isNull);

    final badStatus = _validCatalogMap();
    (badStatus['models'] as List).first['status'] = 'beta';
    expect(ModelCatalog.tryParseJson(jsonEncode(badStatus)), isNull);

    final negSize = _validCatalogMap();
    (negSize['models'] as List).first['sizeBytes'] = -1;
    expect(ModelCatalog.tryParseJson(jsonEncode(negSize)), isNull);
  });

  test('rejects tampered target fileName, .apk targets, sha256, cnPath, and intlUrl', () {
    for (final badFile in [
      '../evil.bbpack',
      'dir/evil.bbpack',
      'a..b.bbpack',
      '.hidden',
      'legacy-pack.apk',
      '',
    ]) {
      final map = _validCatalogMap();
      (((map['models'] as List).first['targets'] as Map)['v79']
              as Map)['fileName'] =
          badFile;
      expect(
        ModelCatalog.tryParseJson(jsonEncode(map)),
        isNull,
        reason: 'fileName=$badFile',
      );
    }

    for (final badSha in [
      'ABC',
      'CBA17CEAC5C3A0E6D9D0F3F90F18DF2F1917576AE0933ADF88DF1E002340BBA3',
      'g' * 64,
    ]) {
      final map = _validCatalogMap();
      (((map['models'] as List).first['targets'] as Map)['v79']
              as Map)['sha256'] =
          badSha;
      expect(
        ModelCatalog.tryParseJson(jsonEncode(map)),
        isNull,
        reason: 'sha256=$badSha',
      );
    }

    for (final badPath in [
      '/abs/foo.apk',
      'a/../b.apk',
      'a/./b.apk',
      'a/%2e%2e/b.apk',
      'a\\b.apk',
      'a//b.apk',
    ]) {
      final map = _validCatalogMap();
      (((map['models'] as List).first['targets'] as Map)['v79']
              as Map)['cnPath'] =
          badPath;
      expect(
        ModelCatalog.tryParseJson(jsonEncode(map)),
        isNull,
        reason: 'cnPath=$badPath',
      );
    }

    for (final badUrl in [
      'http://github.com/keanji-x/bellbird/releases/download/v1/a.apk',
      'https://evil.example.com/keanji-x/bellbird/a.apk',
      'https://github.com/other/bellbird/releases/download/v1/a.apk',
      'https://github.com:443/keanji-x/bellbird/releases/download/v1/a.apk',
      'https://github.com:8443/keanji-x/bellbird/releases/download/v1/a.apk',
      'https://user@github.com/keanji-x/bellbird/releases/download/v1/a.apk',
      'https://@github.com/keanji-x/bellbird/releases/download/v1/a.apk',
      'https://github.com/keanji-x/bellbird/../other/a.apk',
      'https://github.com/keanji-x/bellbird/%2e%2e/other/a.apk',
      'https://github.com/keanji-x/bellbird/a%2fb.apk',
      'https://github.com/keanji-x/bellbird/a%5cb.apk',
      'https://github.com/keanji-x/bellbird/a%00b.apk',
      'https://github.com/keanji-x/bellbird/a%0Ab.apk',
      'https://github.com/keanji-x/bellbird/a%7Fb.apk',
      'https://github.com/keanji-x/bellbird/%252e%252e/a.apk',
      'https://github.com/keanji-x/bellbird/foo%FF.apk',
      'https://github.com/keanji-x/bellbird/foo%ZZ.apk',
      'https://github.com/keanji-x/bellbird/foo%2',
      'https://github.com/keanji-x/bellbird/a\\b.apk',
      'https://github.com/keanji-x/bellbird/a.apk\n',
      'https://github.com/keanji-x/bellbird/a.apk ',
    ]) {
      final map = _validCatalogMap();
      (((map['models'] as List).first['targets'] as Map)['v79']
              as Map)['intlUrl'] =
          badUrl;
      expect(
        ModelCatalog.tryParseJson(jsonEncode(map)),
        isNull,
        reason: 'intlUrl=$badUrl',
      );
    }

    // Raw Unicode path remains accepted (matching Kotlin policy).
    final unicodeMap = _validCatalogMap();
    (((unicodeMap['models'] as List).first['targets'] as Map)['v79']
            as Map)['intlUrl'] =
        'https://github.com/keanji-x/bellbird/releases/download/v1/模型.apk';
    expect(ModelCatalog.tryParseJson(jsonEncode(unicodeMap)), isNotNull);

    // UTF-8 byte cap rejects >256 KiB multibyte payloads even when UTF-16 length <= 256 KiB.
    final oversizedUtf8Map = _validCatalogMap();
    (oversizedUtf8Map['models'] as List).first['name'] = '中' * 90000;
    final oversizedUtf8Json = jsonEncode(oversizedUtf8Map);
    expect(oversizedUtf8Json.length, lessThan(262144));
    expect(utf8.encode(oversizedUtf8Json).length, greaterThan(262144));
    expect(ModelCatalog.tryParseJson(oversizedUtf8Json), isNull);
  });

  test('validates minAppVersionCode and isDirectDownload', () {
    final map = jsonDecode(jsonEncode(_validCatalogMap())) as Map<String, dynamic>;
    final target =
        ((map['models'] as List).first['targets'] as Map)['v79']
            as Map<String, dynamic>;
    expect(
      ModelCatalog.tryParseJson(jsonEncode(map))!.models.first.targets['v79']!.minAppVersionCode,
      1,
    );
    expect(
      ModelCatalog.tryParseJson(jsonEncode(map))!.models.first.targets['v79']!.isDirectDownload,
      isTrue,
    );

    target['fileName'] = 'voxcpm2-v4-v79.bbpack';
    target['minAppVersionCode'] = 400;
    final parsedBbpack =
        ModelCatalog.tryParseJson(jsonEncode(map))!.models.first.targets['v79']!;
    expect(parsedBbpack.minAppVersionCode, 400);
    expect(parsedBbpack.isDirectDownload, isTrue);

    target['fileName'] = 'voxcpm2.qtts';
    expect(
      ModelCatalog.tryParseJson(jsonEncode(map))!.models.first.targets['v79']!.isDirectDownload,
      isTrue,
    );

    target['fileName'] = 'bellbird-model-v1-sd8elite-v79.apk';
    expect(ModelCatalog.tryParseJson(jsonEncode(map)), isNull);
    target['fileName'] = 'voxcpm2-v4-v79.bbpack';

    for (final badMinCode in [-1, 1.5, '10', true, null]) {
      target['minAppVersionCode'] = badMinCode;
      expect(
        ModelCatalog.tryParseJson(jsonEncode(map)),
        isNull,
        reason: 'minAppVersionCode=$badMinCode',
      );
    }
    expect(
      ModelCatalog.tryParseJson(
        jsonEncode(map).replaceFirst('"minAppVersionCode":null', '"minAppVersionCode":1.0'),
      ),
      isNull,
    );
  });

  test('ModelCatalog.active loads assets/models.json once and keeps bundled fallback isolated from remote updates', () async {
    addTearDown(ModelCatalog.resetActiveForTest);
    ModelCatalog.resetActiveForTest();
    expect(ModelCatalog.active, same(ModelCatalog.empty));
    expect(ModelCatalog.empty.models, isEmpty);

    final remote = ModelCatalog.tryParseJson('''
{
  "schemaVersion": 1,
  "updatedAt": "2026-12-25",
  "models": [
    {
      "id": "ace_flash",
      "name": "ACE-Step Flash Music 2.0B",
      "sizeBytes": 2147483648,
      "capabilities": ["music_generation"],
      "status": "available",
      "targets": {
        "v79": {
          "version": "v1",
          "fileName": "ace-step-turbo-v79.bbpack",
          "sizeBytes": 2147483648,
          "sha256": "",
          "minAppVersionCode": 1,
          "cnPath": "",
          "intlUrl": ""
        }
      }
    },
    {
      "id": "future_music_slot",
      "name": "Placeholder",
      "sizeBytes": 0,
      "capabilities": ["music_generation"],
      "status": "coming_soon",
      "targets": {}
    }
  ]
}
''')!;
    // Simulate remote catalog arriving BEFORE bundled asset load finishes.
    ModelCatalog.updateActive(remote, isRemote: true);
    expect(ModelCatalog.active.models.first.id, 'ace_flash');
    expect(ModelCatalog.active.models.first.isComingSoonMusicPlaceholder, isFalse);
    expect(ModelCatalog.active.models.last.isComingSoonMusicPlaceholder, isTrue);

    // ensureBundledLoaded() must strictly return assets/models.json (NOT remote)
    // and must NOT overwrite the newer remote active catalog.
    final loaded = await ModelCatalog.ensureBundledLoaded();
    expect(loaded.models, hasLength(3));
    expect(loaded.models.map((m) => m.id), [
      'voxcpm2',
      'ming_dense',
      'music_gen',
    ]);
    expect(ModelCatalog.bundled.models.map((m) => m.id), [
      'voxcpm2',
      'ming_dense',
      'music_gen',
    ]);
    expect(ModelCatalog.active.models.first.id, 'ace_flash');

    // Subsequent bundled update still never overwrites active remote catalog.
    ModelCatalog.updateActive(loaded);
    expect(ModelCatalog.active.models.first.id, 'ace_flash');
  });

  test('ModelTargetArtifact parses optional capability fields strictly', () {
    const base = {
      'version': 'v1',
      'fileName': 'vox-v73.bbpack',
      'sizeBytes': 1024,
      'sha256': '',
      'cnPath': '',
      'intlUrl': '',
    };
    final omitted = ModelTargetArtifact.tryFromMap(base)!;
    expect(omitted.requiresFp16, isNull);
    expect(omitted.minVtcmMb, 0);

    final valid = ModelTargetArtifact.tryFromMap({
      ...base,
      'requiresFp16': true,
      'minVtcmMb': 12,
    })!;
    expect(valid.requiresFp16, isTrue);
    expect(valid.minVtcmMb, 12);

    for (final bad in [
      {...base, 'requiresFp16': 'true'},
      {...base, 'minVtcmMb': -1},
      {...base, 'minVtcmMb': 65},
      {...base, 'minVtcmMb': 4.0},
    ]) {
      expect(ModelTargetArtifact.tryFromMap(bad), isNull, reason: '$bad');
    }
  });
}
