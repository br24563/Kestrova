const test = require('node:test');
const assert = require('node:assert');
const { compiledTraceWarning } = require('./trace-warning');

const without = { features: { compiled_trace: false } };
const withTrace = { features: { compiled_trace: true } };

test('no warning when the compiled trace loaded', () => {
  assert.strictEqual(compiledTraceWarning(withTrace, 'darwin', 'x64'), null);
  assert.strictEqual(compiledTraceWarning(withTrace, 'win32', 'x64'), null);
});

test('no warning from an engine too old to report it', () => {
  assert.strictEqual(compiledTraceWarning({ features: {} }, 'darwin', 'x64'), null);
  assert.strictEqual(compiledTraceWarning(null, 'darwin', 'x64'), null);
});

test('Intel Macs are told they are unsupported', () => {
  const w = compiledTraceWarning(without, 'darwin', 'x64');
  assert.match(w.message, /Intel Macs are not supported/);
  assert.match(w.detail, /slower/);
});

test('anywhere else the missing trace is named plainly', () => {
  const w = compiledTraceWarning(without, 'win32', 'x64');
  assert.match(w.message, /compiled ray trace is not available/);
  assert.doesNotMatch(w.detail, /Mac/);
});
