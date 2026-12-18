"""Bounded input/formula precheck, not the student's reproduction or a full figure remake."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent

def mixing(t12, t13, t23, delta):
    s12, s13, s23 = np.sin([t12, t13, t23])
    c12, c13, c23 = np.cos([t12, t13, t23])
    return np.array([
        [c12*c13, s12*c13, s13*np.exp(-1j*delta)],
        [-s12*c23-c12*s23*s13*np.exp(1j*delta), c12*c23-s12*s23*s13*np.exp(1j*delta), s23*c13],
        [s12*s23-c12*c23*s13*np.exp(1j*delta), -c12*s23-s12*c23*s13*np.exp(1j*delta), c23*c13],
    ], dtype=complex)

def exact(L, E, q13, delta, eta, anti=False):
    t12 = np.arcsin(np.sqrt(.8))/2
    t13 = np.arcsin(np.sqrt(q13))/2
    U = mixing(t12, t13, np.pi/4, delta)
    if anti:
        U = U.conj()
    mass = U @ np.diag([0, 5e-5, 3e-3]) @ U.conj().T
    A = 1.52e-4*eta*E*(-1 if anti else 1)
    mass += np.diag([A, 0, 0])
    vals, vectors = np.linalg.eigh(mass)
    S = (vectors*np.exp(-1j*2*1.27*L/E*vals)) @ vectors.conj().T
    return float(abs(S[0, 1])**2), S

def approximate(L, E, q13, delta, eta):
    t12 = np.arcsin(np.sqrt(.8))/2
    t13 = np.arcsin(np.sqrt(q13))/2
    phase = 1.27*3e-3*L/E
    ahat = 1.52e-4*eta*E/3e-3
    x = np.sin(np.pi/4)*np.sin(2*t13)
    y = (5e-5/3e-3)*np.cos(np.pi/4)*np.sin(2*t12)
    f = phase*np.sinc((1-ahat)*phase/np.pi)
    fb = phase*np.sinc((1+ahat)*phase/np.pi)
    g = phase*np.sinc(ahat*phase/np.pi)
    p = x*x*f*f + 2*x*y*f*g*np.cos(delta+phase) + y*y*g*g
    pb = x*x*fb*fb + 2*x*y*fb*g*np.cos(delta-phase) + y*y*g*g
    return float(p), float(pb)

def run():
    L = 1290.
    eta = 1.474359 + .9*(1.516450-1.474359)
    phases = [3*np.pi/4, np.pi/2, np.pi]
    cases = []
    for phase in phases:
        E = 1.27*3e-3*L/phase
        for q13 in [.01, .00298]:
            for delta in [0, np.pi/2, np.pi, 3*np.pi/2]:
                p, pb = approximate(L, E, q13, delta, eta)
                pe, S = exact(L, E, q13, delta, eta)
                pbe, Sb = exact(L, E, q13, delta, eta, True)
                assert np.max(abs(S.conj().T @ S - np.eye(3))) < 1e-13
                assert 0 <= pe <= 1 and 0 <= pbe <= 1
                cases.append(dict(phase=phase,E_GeV=E,sin2_2theta13=q13,delta=delta,
                    approximate=[p,pb],exact=[pe,pbe],max_absolute_difference=max(abs(p-pe),abs(pb-pbe))))
    E = 1.27*3e-3*L/phases[0]
    pair_a = approximate(L,E,.01,0,eta)
    pair_b = approximate(L,E,.00298,1.48*np.pi,eta)
    zero, S0 = exact(0, 2.5, .01, .7, eta)
    assert np.max(abs(S0-np.eye(3))) < 1e-13
    v, _ = exact(L,E,.01,0,0)
    vb, _ = exact(L,E,.01,0,0,True)
    assert abs(v-vb) < 1e-13
    matter, _ = exact(L,E,.01,0,eta)
    matterb, _ = exact(L,E,.01,0,eta,True)
    result = dict(scope='24 historical Fig.2 parameter/phase points; not complete figure reproduction, density reconstruction, event-rate fit, or student mastery',
        input_note='Historical 1.27 phase and 1.52e-4 matter coefficient, both also used in the diagonalization to isolate approximation differences',
        L_km=L,eta=eta,eta_source='Linear interpolation at 1290 km of Table IV 1200/1300 values; interpolation is declared, not an exact author input file',
        energy_note='Energy derived from exact stated Delta; figure labels are rounded',
        max_absolute_approximation_difference=max(c['max_absolute_difference'] for c in cases),
        quoted_degenerate_pair=dict(point_a=pair_a,point_b=pair_b,max_absolute_probability_difference=max(abs(a-b) for a,b in zip(pair_a,pair_b)),note='Paper parameters/1.48*pi are rounded, so equality is not exact'),
        matter_delta_zero_asymmetry=matter-matterb,
        cases=cases)
    (ROOT/'classical_input_precheck.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('eta:',eta,'maximum absolute approximation difference:',result['max_absolute_approximation_difference'])
    print('paper rounded-pair residual:',result['quoted_degenerate_pair']['max_absolute_probability_difference'])
    print('matter asymmetry at delta=0:',result['matter_delta_zero_asymmetry'])

if __name__ == '__main__':
    run()
