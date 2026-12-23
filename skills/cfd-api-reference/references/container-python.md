# Container Python Environment Pitfalls

Verified, task-agnostic Python library version contracts inside `/opt/venv/bin/python`.

<!-- PITFALL_ENTRIES_START -->
### [numpy2-trapz-removed] Container runs NumPy 2.x where `np.trapz` is removed
- **Tool**: Python / NumPy 2.x
- **Symptom**: `AttributeError: module 'numpy' has no attribute 'trapz'`.
- **Root Cause**: `numpy.trapz` was deprecated and removed in NumPy 2.x.
- **Fix**: Use `np.trapezoid(y, x)` for trapezoidal numerical integration.
<!-- PITFALL_ENTRIES_END -->
