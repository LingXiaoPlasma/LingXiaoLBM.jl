module TimerUtils

using LingXiaoCompute.TimerUtils:
    @optional_timeit,
    @_cpu_batch,
    @_fast_bcast!,
    @_fma,
    _IN_CPU_BATCH,
    _host_array

export @optional_timeit, @_cpu_batch, @_fast_bcast!, @_fma, _host_array, _IN_CPU_BATCH

end # module TimerUtils
