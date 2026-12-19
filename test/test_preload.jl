if !@isdefined(_LINGXIAOLBM_TEST_PRELOAD_LOADED)
    const _LINGXIAOLBM_TEST_PRELOAD_LOADED = true

    using IonosphereElectrodynamics: IonosphereElectrodynamics, IonosphereConfig, UniformConductance
    using JLD2: JLD2
    using ReadVTK: ReadVTK
    using WriteVTK: WriteVTK
end
