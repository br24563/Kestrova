// The warning shown when the optics engine runs without its compiled ray
// trace (ROADMAP.md, Decision 10). The engine reports it in /api/health as
// features.compiled_trace; it is missing on Intel Macs, where Numba has no
// prebuilt compiler, and every trace then runs in NumPy, far more slowly.

function compiledTraceWarning(health, platform, arch) {
  const features = (health && health.features) || {};
  if (features.compiled_trace !== false) return null;
  const intelMac = platform === 'darwin' && arch === 'x64';
  return {
    title: 'Kestrova',
    message: intelMac
      ? 'Intel Macs are not supported'
      : 'The compiled ray trace is not available',
    detail:
      (intelMac
        ? 'Kestrova runs on this Mac, but without its compiled ray trace, ' +
          'which needs an Apple Silicon Mac. '
        : 'Kestrova runs, but without its compiled ray trace. ') +
      'Results are the same; ray tracing, analysis and optimization are ' +
      'much slower.',
  };
}

module.exports = { compiledTraceWarning };
