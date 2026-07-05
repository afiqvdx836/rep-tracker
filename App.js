import { useEffect, useState, useMemo, useRef } from 'react';
import {
  StyleSheet,
  Text,
  View,
  StatusBar,
  Platform,
  TouchableOpacity,
  Animated,
} from 'react-native';
import {
  Camera,
  useCameraDevice,
  useCameraPermission,
  useFrameProcessor,
} from 'react-native-vision-camera';
import { useTensorflowModel } from 'react-native-fast-tflite';
import { useResizePlugin } from 'vision-camera-resize-plugin';
import { NitroModules } from 'react-native-nitro-modules';
import { useRunOnJS } from 'react-native-worklets-core';
import { usePushupTracker } from './utils/poseLogic';

// ─────────────────────────────────────────────────────────────────────────────
// MoveNet keypoint indices:
//   5=left_shoulder, 6=right_shoulder
//   7=left_elbow,    8=right_elbow
//   9=left_wrist,   10=right_wrist
// ─────────────────────────────────────────────────────────────────────────────
const MODEL_INPUT_SIZE = 192;
const CONFIDENCE_THRESHOLD = 0.25;

// Up/Down angle thresholds for pushup / pullup detection
const ANGLE_DOWN = 90;  // elbow fully bent
const ANGLE_UP = 150;   // arm extended

export default function App() {
  // ── Camera permission ───────────────────────────────────────────────────
  const { hasPermission, requestPermission } = useCameraPermission();

  useEffect(() => {
    if (!hasPermission) {
      requestPermission();
    }
  }, []);

  // ── Camera device (front-facing for push-ups / pull-ups) ───────────────
  const device = useCameraDevice('front');

  // ── TFLite model ────────────────────────────────────────────────────────
  const objectDetection = useTensorflowModel(
    require('./assets/movenet_lightning.tflite'),
    [] // delegates — empty = CPU
  );

  console.log('[DEBUG-JS]', {
    hasPermission,
    deviceDetected: !!device,
    deviceId: device?.id,
    deviceName: device?.name,
    modelState: objectDetection?.state
  });
  const model = objectDetection.state === 'loaded' ? objectDetection.model : undefined;

  // Box the model so it can be captured by the Worklet runtime
  // (VisionCamera v4 requires this; not needed in v5)
  const boxedModel = useMemo(
    () => (model != null ? NitroModules.box(model) : undefined),
    [model]
  );

  // ── Rep counting state ──────────────────────────────────────────────────
  const [repCount, setRepCount] = useState(0);

  // Tracks arm phase across frames on the worklet thread
  const phaseRef = useRef('up'); // 'up' | 'down'

  // useRunOnJS: callable from a worklet — hops to the JS thread to update state
  const incrementRep = useRunOnJS(() => {
    setRepCount((prev) => prev + 1);
  }, []);

  // ── Resize plugin ───────────────────────────────────────────────────────
  const { resize } = useResizePlugin();

  // ── Frame Processor ─────────────────────────────────────────────────────
  const frameProcessor = useFrameProcessor(
    (frame) => {
      'worklet';
      if (boxedModel == null) {
        return;
      }

      const tflite = boxedModel.unbox();

      // 1. Resize frame to 192×192 RGB uint8
      const resized = resize(frame, {
        scale: { width: MODEL_INPUT_SIZE, height: MODEL_INPUT_SIZE },
        pixelFormat: 'rgb',
        dataType: 'uint8',
      });

      // 2. Slice the buffer correctly — TypedArray can have non-zero byteOffset
      const inputBuffer = resized.buffer.slice(
        resized.byteOffset,
        resized.byteOffset + resized.byteLength
      );

      // 3. Run inference synchronously on the background thread
      const outputs = tflite.runSync([inputBuffer]);

      // 4. Parse MoveNet output: [1, 1, 17, 3] float32
      //    Each keypoint is [y, x, confidence] in normalised coords [0..1]
      const keypoints = new Float32Array(outputs[0]);

      // Helper to extract a keypoint by index (each entry = 3 floats)
      const kp = (idx) => ({
        y: keypoints[idx * 3],
        x: keypoints[idx * 3 + 1],
        score: keypoints[idx * 3 + 2],
      });

      // Prefer left side; fall back to right if confidence is too low
      const leftShoulder = kp(5);
      const leftElbow    = kp(7);
      const leftWrist    = kp(9);
      const rightShoulder = kp(6);
      const rightElbow    = kp(8);
      const rightWrist    = kp(10);

      let shoulder, elbow, wrist;
      if (
        leftShoulder.score > CONFIDENCE_THRESHOLD &&
        leftElbow.score   > CONFIDENCE_THRESHOLD &&
        leftWrist.score   > CONFIDENCE_THRESHOLD
      ) {
        shoulder = leftShoulder;
        elbow    = leftElbow;
        wrist    = leftWrist;
      } else if (
        rightShoulder.score > CONFIDENCE_THRESHOLD &&
        rightElbow.score    > CONFIDENCE_THRESHOLD &&
        rightWrist.score    > CONFIDENCE_THRESHOLD
      ) {
        shoulder = rightShoulder;
        elbow    = rightElbow;
        wrist    = rightWrist;
      } else {
        return; // not enough confidence
      }

      // 5. Calculate elbow angle (law of cosines)
      const radToDeg = (r) => (r * 180) / Math.PI;
      const dist = (a, b) =>
        Math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2);

      const a = dist(wrist, elbow);
      const b = dist(shoulder, elbow);
      const c = dist(wrist, shoulder);
      const cosAngle = (a * a + b * b - c * c) / (2 * a * b);
      const angle = radToDeg(Math.acos(Math.max(-1, Math.min(1, cosAngle))));

      // 6. State machine: detect rep (arm bends down then extends up)
      if (angle < ANGLE_DOWN) {
        phaseRef.current = 'down';
      } else if (angle > ANGLE_UP && phaseRef.current === 'down') {
        phaseRef.current = 'up';
        incrementRep();
      }
    },
    [boxedModel, incrementRep]
  );

  // ── Accelerometer fallback (from poseLogic.js) ──────────────────────────
  // Kept available as a hook but not used while camera AI is active
  const { manualCount } = usePushupTracker();

  // ── Loading state ────────────────────────────────────────────────────────
  const isModelLoading = objectDetection.state !== 'loaded';

  // ── Permission screens ───────────────────────────────────────────────────
  if (!hasPermission) {
    return (
      <View style={styles.fallback}>
        <StatusBar barStyle="light-content" />
        <Text style={styles.fallbackIcon}>📷</Text>
        <Text style={styles.fallbackText}>Camera Access Required</Text>
        <Text style={styles.fallbackSubText}>
          Rep Tracker needs camera permission to detect your movement.
        </Text>
        <TouchableOpacity style={styles.grantButton} onPress={requestPermission}>
          <Text style={styles.grantButtonText}>Grant Camera Access</Text>
        </TouchableOpacity>
      </View>
    );
  }

  if (!device) {
    return (
      <View style={styles.fallback}>
        <StatusBar barStyle="light-content" />
        <Text style={styles.fallbackIcon}>📷</Text>
        <Text style={styles.fallbackText}>No Camera Found</Text>
        <Text style={styles.fallbackSubText}>
          A front-facing camera is required.
        </Text>
      </View>
    );
  }

  if (isModelLoading) {
    return (
      <View style={styles.fallback}>
        <StatusBar barStyle="light-content" />
        <Text style={styles.fallbackIcon}>🤖</Text>
        <Text style={styles.fallbackText}>Loading AI Model…</Text>
        <Text style={styles.fallbackSubText}>
          Please wait while the MoveNet model is initialized.
        </Text>
      </View>
    );
  }

  return (
    <View style={styles.container}>
      <StatusBar barStyle="light-content" translucent backgroundColor="transparent" />

      <View style={styles.cameraContainer}>
        <Camera
          key={device.id}
          style={styles.camera}
          device={device}
          isActive={true}
          resizeMode="cover"
          frameProcessor={frameProcessor}
          onInitialized={() => console.log('[DEBUG-JS] Camera successfully initialized!')}
          onError={(error) => console.error('[DEBUG-JS] Camera runtime error:', error)}
        />
      </View>

      {/* Dark gradient overlay */}
      <View style={styles.gradientOverlay} pointerEvents="none" />

      {/* UI Overlay */}
      <View style={styles.overlay}>
        {/* Header */}
        <View style={styles.header}>
          <Text style={styles.appTitle}>REP TRACKER</Text>
          {isModelLoading && (
            <View style={styles.loadingBadge}>
              <Text style={styles.loadingBadgeText}>AI Loading…</Text>
            </View>
          )}
        </View>

        {/* Rep Counter */}
        <View style={styles.repCounterContainer}>
          <Text style={styles.repLabel}>REPS</Text>
          <Text style={styles.repCount}>{repCount}</Text>

          {/* Manual +1 tap for debugging / fallback */}
          <TouchableOpacity style={styles.manualBtn} onPress={() => setRepCount((p) => p + 1)}>
            <Text style={styles.manualBtnText}>+ Manual Rep</Text>
          </TouchableOpacity>

          <TouchableOpacity style={styles.resetBtn} onPress={() => setRepCount(0)}>
            <Text style={styles.resetBtnText}>Reset</Text>
          </TouchableOpacity>
        </View>

        {/* Silhouette guide */}
        <View style={styles.silhouetteContainer}>
          <View style={styles.silhouetteBox}>
            <Text style={styles.silhouetteText}>
              {isModelLoading
                ? 'Loading AI model…'
                : 'Position yourself\nso your full body\nis visible'}
            </Text>
          </View>
        </View>

        {/* Status bar */}
        <View style={styles.statusBar}>
          <View style={[styles.statusDot, { backgroundColor: isModelLoading ? '#f59e0b' : '#22c55e' }]} />
          <Text style={styles.statusText}>
            {isModelLoading ? 'Model loading' : 'AI Active • MoveNet Lightning'}
          </Text>
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  // ── Root ──────────────────────────────────────────
  container: {
    flex: 1,
    backgroundColor: '#000',
  },

  // ── Camera ────────────────────────────────────────
  cameraContainer: {
    flex: 1,
    backgroundColor: 'transparent',
  },
  camera: {
    flex: 1,
  },

  // ── Gradient overlay ──────────────────────────────
  gradientOverlay: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    backgroundColor: 'rgba(0,0,0,0.3)',
  },

  // ── Overlay container ──────────────────────────────
  overlay: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    justifyContent: 'space-between',
    paddingTop: Platform.OS === 'ios' ? 60 : 48,
    paddingBottom: 36,
    paddingHorizontal: 20,
  },

  // ── Header ────────────────────────────────────────
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  appTitle: {
    color: '#fff',
    fontSize: 14,
    fontWeight: '700',
    letterSpacing: 5,
    opacity: 0.85,
  },
  loadingBadge: {
    backgroundColor: 'rgba(245,158,11,0.25)',
    borderRadius: 12,
    borderWidth: 1,
    borderColor: 'rgba(245,158,11,0.5)',
    paddingHorizontal: 10,
    paddingVertical: 4,
  },
  loadingBadgeText: {
    color: '#f59e0b',
    fontSize: 12,
    fontWeight: '600',
  },

  // ── Rep Counter ───────────────────────────────────
  repCounterContainer: {
    alignSelf: 'center',
    alignItems: 'center',
    backgroundColor: 'rgba(0,0,0,0.55)',
    borderRadius: 28,
    paddingHorizontal: 48,
    paddingVertical: 24,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.12)',
  },
  repLabel: {
    color: 'rgba(255,255,255,0.65)',
    fontSize: 14,
    fontWeight: '700',
    letterSpacing: 5,
    marginBottom: 4,
  },
  repCount: {
    color: '#fff',
    fontSize: 100,
    fontWeight: '800',
    lineHeight: 110,
    fontVariant: ['tabular-nums'],
  },
  manualBtn: {
    marginTop: 12,
    backgroundColor: 'rgba(255,255,255,0.1)',
    borderRadius: 10,
    paddingHorizontal: 20,
    paddingVertical: 8,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.2)',
  },
  manualBtnText: {
    color: 'rgba(255,255,255,0.8)',
    fontSize: 13,
    fontWeight: '600',
  },
  resetBtn: {
    marginTop: 8,
    paddingHorizontal: 16,
    paddingVertical: 6,
  },
  resetBtnText: {
    color: 'rgba(255,255,255,0.4)',
    fontSize: 12,
    fontWeight: '500',
  },

  // ── Silhouette Guide ──────────────────────────────
  silhouetteContainer: {
    alignItems: 'center',
  },
  silhouetteBox: {
    width: 200,
    height: 260,
    borderWidth: 2,
    borderColor: 'rgba(255,255,255,0.3)',
    borderStyle: 'dashed',
    borderRadius: 24,
    justifyContent: 'center',
    alignItems: 'center',
    backgroundColor: 'rgba(255,255,255,0.04)',
  },
  silhouetteText: {
    color: 'rgba(255,255,255,0.5)',
    fontSize: 14,
    fontWeight: '500',
    textAlign: 'center',
    lineHeight: 22,
  },

  // ── Status bar ────────────────────────────────────
  statusBar: {
    flexDirection: 'row',
    alignItems: 'center',
    alignSelf: 'center',
    backgroundColor: 'rgba(0,0,0,0.4)',
    borderRadius: 20,
    paddingHorizontal: 14,
    paddingVertical: 8,
    gap: 8,
  },
  statusDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
  },
  statusText: {
    color: 'rgba(255,255,255,0.7)',
    fontSize: 12,
    fontWeight: '500',
  },

  // ── Fallback screens ──────────────────────────────
  fallback: {
    flex: 1,
    backgroundColor: '#0a0a0a',
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: 40,
    gap: 12,
  },
  fallbackIcon: {
    fontSize: 56,
    marginBottom: 8,
  },
  fallbackText: {
    color: '#fff',
    fontSize: 20,
    fontWeight: '700',
    textAlign: 'center',
  },
  fallbackSubText: {
    color: 'rgba(255,255,255,0.45)',
    fontSize: 14,
    textAlign: 'center',
    lineHeight: 22,
    marginBottom: 8,
  },
  grantButton: {
    backgroundColor: 'rgba(255,255,255,0.1)',
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.25)',
    borderRadius: 14,
    paddingHorizontal: 32,
    paddingVertical: 14,
    marginTop: 8,
  },
  grantButtonText: {
    color: '#fff',
    fontSize: 16,
    fontWeight: '600',
  },
});
