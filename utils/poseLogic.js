import { useState, useEffect, useRef } from 'react';

// Try to import Accelerometer — may be undefined if native module isn't built yet
let Accelerometer = null;
try {
  Accelerometer = require('expo-sensors/build/Accelerometer').Accelerometer;
} catch (e) {
  console.warn('Accelerometer native module not available:', e.message);
}

/**
 * Custom React hook that tracks push-up repetitions using the
 * device accelerometer.
 *
 * How it works:
 * - The phone should be placed face-down on the floor beneath the user.
 * - During a push-up, the phone experiences changes in the Z-axis
 *   acceleration as the user's body moves up and down.
 * - The hook detects peaks and valleys in a smoothed Z-axis signal
 *   to count complete push-up reps.
 *
 * Falls back to manual tap-to-count if the native sensor module
 * isn't available in the build.
 *
 * @returns {{ repCount, isTracking, zValue, phase, sensorAvailable, startTracking, stopTracking, resetCount, manualCount }}
 */
export function usePushupTracker({
  downThreshold = -0.85,
  upThreshold = -0.65,
  updateInterval = 100,
} = {}) {
  const [repCount, setRepCount] = useState(0);
  const [isTracking, setIsTracking] = useState(false);
  const [zValue, setZValue] = useState(0);
  const [phase, setPhase] = useState('up'); // 'up' | 'down'

  const sensorAvailable = Accelerometer != null;

  const phaseRef = useRef('up');
  const subscriptionRef = useRef(null);
  const smoothedZRef = useRef(0);

  // Exponential moving average factor (0–1).
  const SMOOTHING = 0.3;

  useEffect(() => {
    return () => {
      if (subscriptionRef.current) {
        subscriptionRef.current.remove();
        subscriptionRef.current = null;
      }
    };
  }, []);

  const startTracking = () => {
    if (!Accelerometer) {
      // Sensor not available — just toggle tracking state for manual mode
      setIsTracking(true);
      return;
    }

    if (subscriptionRef.current) return; // already tracking

    Accelerometer.setUpdateInterval(updateInterval);

    subscriptionRef.current = Accelerometer.addListener(({ z }) => {
      smoothedZRef.current =
        SMOOTHING * z + (1 - SMOOTHING) * smoothedZRef.current;

      const smoothedZ = smoothedZRef.current;
      setZValue(smoothedZ);

      if (smoothedZ < downThreshold) {
        if (phaseRef.current !== 'down') {
          phaseRef.current = 'down';
          setPhase('down');
        }
      } else if (smoothedZ > upThreshold && phaseRef.current === 'down') {
        phaseRef.current = 'up';
        setPhase('up');
        setRepCount((prev) => prev + 1);
      }
    });

    setIsTracking(true);
  };

  const stopTracking = () => {
    if (subscriptionRef.current) {
      subscriptionRef.current.remove();
      subscriptionRef.current = null;
    }
    setIsTracking(false);
  };

  const resetCount = () => {
    setRepCount(0);
    phaseRef.current = 'up';
    setPhase('up');
    smoothedZRef.current = 0;
  };

  // Manual count — for use when sensor is unavailable
  const manualCount = () => {
    setRepCount((prev) => prev + 1);
  };

  return {
    repCount,
    isTracking,
    zValue,
    phase,
    sensorAvailable,
    startTracking,
    stopTracking,
    resetCount,
    manualCount,
  };
}
