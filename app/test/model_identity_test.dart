import 'package:bellbird/models/model_identity.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  group('bbpack source key parsing', () {
    test('parses valid 3-part privacy-safe source key', () {
      final parsed = BbpackSourceKey.tryParse('bbpack:voxcpm2-v79:abc123');
      expect(parsed, isNotNull);
      expect(parsed!.packId, 'voxcpm2-v79');
      expect(parsed.fingerprint, 'abc123');
      expect(parsed.isStrictPrivacySafe, isTrue);
      expect(parseBbpackPackId('bbpack:voxcpm2-v79:abc123', strict: true), 'voxcpm2-v79');
      expect(parseBbpackPackId('bbpack:voxcpm2-v79:abc123'), 'voxcpm2-v79');
    });

    test('rejects malformed or unsafe packIds in strict mode', () {
      expect(parseBbpackPackId('bbpack:../evil:sig', strict: true), isNull);
      expect(parseBbpackPackId('bbpack:UPPER:sig', strict: true), isNull);
      expect(parseBbpackPackId('bbpack:only-two-parts', strict: true), isNull);
      expect(parseBbpackPackId('bbpack:a:b:extra', strict: true), isNull);
      expect(parseBbpackPackId('bbpack::sig', strict: true), isNull);
      expect(parseBbpackPackId('private_files', strict: true), isNull);

      // Non-strict mode still extracts non-empty packId for internal routing.
      expect(parseBbpackPackId('bbpack:only-two-parts'), 'only-two-parts');
      expect(parseBbpackPackId('bbpack:vox_v79:sig:extra'), 'vox_v79');
      expect(parseBbpackPackId('bbpack::sig'), isNull);
      expect(parseBbpackPackId('bbpack:'), isNull);
      expect(isBbpackSourceKey('  bbpack:foo:bar  '), isTrue);
      expect(isBbpackSourceKey('private_files'), isFalse);
    });
  });

  group('stem and official bundled helpers', () {
    test('strips directory separators and extension case-insensitively', () {
      expect(modelFileStem('/a/b/VoxCPM2.QTTS', '.qtts'), 'voxcpm2');
      expect(modelFileStem(r'dir\ace-flash-v79.bbpack', '.bbpack'), 'ace-flash-v79');
      expect(modelFileStem('plain', '.qtts'), 'plain');
    });

    test('recognizes only allowlisted APK-bundled filenames', () {
      expect(officialBundledModelStem('models/model.qtts'), 'model');
      expect(officialBundledModelStem(r'dir\voxcpm2.qtts'), 'voxcpm2');
      expect(officialBundledModelStem('voxcpm_1.5.qtts'), 'voxcpm_1.5');
      expect(officialBundledModelStem('user_private.qtts'), isNull);
    });
  });

  group('catalog entry matching', () {
    test('matches bbpack by modelId or target filename stem', () {
      expect(
        installedModelMatchesCatalogEntry(
          isBbpack: true,
          fileName: 'archive.bbpack',
          modelId: 'Ming_Dense',
          packId: 'other-pack',
          entryId: 'ming_dense',
        ),
        isTrue,
      );
      expect(
        installedModelMatchesCatalogEntry(
          isBbpack: true,
          fileName: 'archive.bbpack',
          modelId: null,
          packId: 'ace-flash-v79',
          entryId: 'ace-flash',
          targetFileNames: const ['packs/ace-flash-v79.bbpack'],
        ),
        isTrue,
      );
      expect(
        installedModelMatchesCatalogEntry(
          isBbpack: true,
          fileName: 'ace-flash.bbpack',
          modelId: 'different',
          packId: 'different-pack',
          entryId: 'ace-flash',
          targetFileNames: const ['ace-flash-v79.bbpack'],
        ),
        isFalse,
      );
    });

    test('matches bare qtts strictly by filename stem', () {
      expect(
        installedModelMatchesCatalogEntry(
          isBbpack: false,
          fileName: '/private/VoxCPM2.qtts',
          entryId: 'voxcpm2',
        ),
        isTrue,
      );
      expect(
        installedModelMatchesCatalogEntry(
          isBbpack: false,
          fileName: 'custom.qtts',
          entryId: 'voxcpm2',
        ),
        isFalse,
      );
    });

    test('matchesCatalogEntryIdOrTarget checks entry id and target stems', () {
      expect(
        matchesCatalogEntryIdOrTarget(
          candidateId: 'ACE-FLASH-V79',
          entryId: 'ace-flash',
          targetFileNames: const ['ace-flash-v79.bbpack'],
        ),
        isTrue,
      );
      expect(
        matchesCatalogEntryIdOrTarget(
          candidateId: '   ',
          entryId: 'ace-flash',
        ),
        isFalse,
      );
    });
  });

  group('active target and stamp boundaries', () {
    test('enforces localFileStamp only when both private_files stamps exist', () {
      expect(
        isSameModelTarget(
          engineReady: true,
          activeSourceKey: 'private_files',
          activeModelName: 'model.qtts',
          activeLocalFileStamp: '100:1',
          targetSourceKey: 'private_files',
          targetModelName: 'model.qtts',
          targetLocalFileStamp: '100:2',
        ),
        isFalse,
      );
      expect(
        isSameModelTarget(
          engineReady: true,
          activeSourceKey: 'private_files',
          activeModelName: 'model.qtts',
          activeLocalFileStamp: '100:1',
          targetSourceKey: 'private_files',
          targetModelName: 'model.qtts',
          targetLocalFileStamp: '100:1',
        ),
        isTrue,
      );
      expect(
        isSameModelTarget(
          engineReady: true,
          activeSourceKey: 'private_files',
          activeModelName: 'model.qtts',
          activeLocalFileStamp: '',
          targetSourceKey: 'private_files',
          targetModelName: 'model.qtts',
          targetLocalFileStamp: '100:1',
        ),
        isTrue,
      );
      expect(
        isSameModelTarget(
          engineReady: false,
          activeSourceKey: 'bbpack:a:sig',
          activeModelName: 'm.qtts',
          targetSourceKey: 'bbpack:a:sig',
          targetModelName: 'm.qtts',
        ),
        isFalse,
      );
      expect(
        isSameModelTarget(
          engineReady: true,
          activeSourceKey: 'bbpack:a:sig',
          activeModelName: 'm.qtts',
          targetSourceKey: 'bbpack:a:sig',
          targetModelName: '   ',
        ),
        isFalse,
      );
    });

    test('modelIdentityKey appends stamp only for private_files', () {
      expect(
        modelIdentityKey(
          recordKey: 'private_files:model.qtts',
          sourceKey: 'private_files',
          localFileStamp: '42:9',
        ),
        'private_files:model.qtts#42:9',
      );
      expect(
        modelIdentityKey(
          recordKey: 'bbpack:a:sig:m.qtts',
          sourceKey: 'bbpack:a:sig',
          localFileStamp: '42:9',
        ),
        'bbpack:a:sig:m.qtts',
      );
    });

    test('external, superseded, selected, and candidate id helpers', () {
      expect(
        isExternalActiveSource(
          engineReady: true,
          activeSourceKey: 'private_files',
          activeModelName: 'deleted.qtts',
          hasInstalledMatch: false,
        ),
        isFalse,
      );
      expect(
        isExternalActiveSource(
          engineReady: true,
          activeSourceKey: 'bbpack:vox:old',
          activeModelName: 'm.qtts',
          hasInstalledMatch: false,
        ),
        isFalse,
      );
      expect(
        isExternalActiveSource(
          engineReady: true,
          activeSourceKey: 'local_apk',
          activeModelName: 'model.qtts',
          hasInstalledMatch: false,
        ),
        isTrue,
      );
      expect(
        isSupersededActiveBbpack(
          engineReady: true,
          activeSourceKey: 'bbpack:vox:old',
          activeModelName: 'm.qtts',
          hasExactInstalledMatch: false,
          installedBbpackPackIds: const ['vox', 'other'],
        ),
        isTrue,
      );
      expect(
        isSupersededActiveBbpack(
          engineReady: true,
          activeSourceKey: 'bbpack:vox:old',
          activeModelName: 'm.qtts',
          hasExactInstalledMatch: true,
          installedBbpackPackIds: const ['vox'],
        ),
        isFalse,
      );
      expect(
        selectedLocalFileNameFromEngine(
          engineReady: true,
          activeSourceKey: 'bbpack:vox:sig',
          activeModelName: 'm.qtts',
        ),
        'vox',
      );
      expect(
        selectedLocalFileNameFromEngine(
          engineReady: true,
          activeSourceKey: 'private_files',
          activeModelName: 'custom.qtts',
        ),
        'custom.qtts',
      );
      expect(
        collectBbpackCandidateIds(
          selectedSourceKey: 'bbpack:ace-v79:sig',
          extraCandidateIds: const ['ace-flash', '', null],
        ),
        {'ace-flash', 'ace-v79'},
      );
    });
  });
}
