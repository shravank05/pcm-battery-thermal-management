"""Smooth/linear phase laws, shared by numerical checks and UFL assembly."""
from dataclasses import dataclass

@dataclass(frozen=True)
class PhaseLaw:
    ts: float
    tl: float
    cp_s: float
    cp_l: float
    latent: float
    profile: str

    @classmethod
    def from_config(cls, m, ph):
        w = float(ph['melting_interval_K'])
        if w <= 0:
            raise ValueError('melting_interval_K must be positive for a finite-width law')
        tm = float(m['melting_temperature_K'])
        profile = ph['fraction_profile']
        if profile not in ('linear', 'smoothstep'):
            raise ValueError(profile)
        return cls(tm-w/2, tm+w/2, m['solid_cp_J_kgK'],m['liquid_cp_J_kgK'],m['latent_heat_J_kg'],profile)

    def fraction(self, T, minimum, maximum):
        x = minimum(maximum((T-self.ts)/(self.tl-self.ts),0.0),1.0)
        return x*x*(3-2*x) if self.profile=='smoothstep' else x

    def integral_fraction(self, T, minimum, maximum):
        w = self.tl-self.ts
        x = minimum(maximum((T-self.ts)/w,0.0),1.0)
        integ = x**3-0.5*x**4 if self.profile=='smoothstep' else 0.5*x*x
        return w*integ + maximum(T-self.tl,0.0)

    def enthalpy(self, T, ref, minimum, maximum):
        f = self.fraction
        I = self.integral_fraction
        return (self.cp_s*(T-ref) + (self.cp_l-self.cp_s)*(I(T,minimum,maximum)-I(ref,minimum,maximum))
                + self.latent*(f(T,minimum,maximum)-f(ref,minimum,maximum)))
