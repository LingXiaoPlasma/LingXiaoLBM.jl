module TimerUtils

using LingXiaoBase:
    @optional_timeit,
    @_cpu_batch,
    @_fast_bcast!,
    @_fma,
    _IN_CPU_BATCH,
    _host_array

export @optional_timeit, @_cpu_batch, @_fast_bcast!, @_fma, _host_array, _IN_CPU_BATCH, _fast_sqrt

@inline _fast_sqrt(x::T) where {T <: Base.IEEEFloat} = Base.sqrt_llvm(max(x, zero(T)))
@inline _fast_sqrt(x) = sqrt(max(x, zero(x)))

end # module TimerUtils
