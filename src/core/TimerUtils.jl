module TimerUtils

using TimerOutputs: @timeit

export @optional_timeit

"""
    @optional_timeit(to, label, expr)

Evaluate `expr`, recording elapsed time and allocations under `label` in `to` when
`to !== nothing`. When `to === nothing`, evaluates `expr` directly with zero
instrumentation overhead.
"""
macro optional_timeit(to, label, expr)
    return quote
        local _to = $(esc(to))
        if _to === nothing
            $(esc(expr))
        else
            @timeit _to $(esc(label)) $(esc(expr))
        end
    end
end

end # module TimerUtils
