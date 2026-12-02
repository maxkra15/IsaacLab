* Added explicit native MPM sleeping and bounded working-set configuration through
  ``MPMSleepingCfg``, ``MPMWorkingSetCfg``, ``configure_mpm_sleeping``, and
  ``configure_mpm_working_set``. These opt-in APIs preserve particle identity and
  history, invalidate captured steps before reallocating native resources, and
  require a compatible Newton runtime. Callers own settling, capacity selection,
  and validation of approximate sleeping behavior.
