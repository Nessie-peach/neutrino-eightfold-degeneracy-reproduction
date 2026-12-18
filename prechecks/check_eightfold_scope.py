"""Construct a bounded eight-solution witness for the upgraded scope; not student work."""
from pathlib import Path
import importlib.util
import json
import numpy as np
from scipy.optimize import root

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('classical_inputs', ROOT/'check_classical_inputs.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
L, E, ETA = 300.0, 1.0, 1.2844
D21, ABS_D31 = 5e-5, 3e-3
T12 = np.arcsin(np.sqrt(.8))/2
LOWER = np.arcsin(np.sqrt(.9))/2
UPPER = np.pi/2-LOWER

def coefficients(ordering, t23, energy=E):
    phase = 1.27*ABS_D31*L/energy
    a = 1.52e-4*ETA*energy/ABS_D31
    f = phase*np.sinc((1-a)*phase/np.pi)
    fb = phase*np.sinc((1+a)*phase/np.pi)
    g = phase*np.sinc(a*phase/np.pi)
    y = D21/ABS_D31*np.cos(t23)*np.sin(2*T12)
    co, si = np.cos(phase), np.sin(phase)
    if ordering == 1:
        return np.array([f*f,fb*fb]), np.array([[2*y*f*g*co,-2*y*f*g*si],[2*y*fb*g*co,2*y*fb*g*si]]), y*y*g*g
    return np.array([fb*fb,f*f]), np.array([[-2*y*fb*g*co,-2*y*fb*g*si],[-2*y*f*g*co,2*y*f*g*si]]), y*y*g*g

def approx(q, delta, ordering, t23, energy=E):
    a,b,c = coefficients(ordering,t23,energy)
    x = np.sin(t23)*np.sqrt(q)
    return a*x*x + b@np.array([x*np.cos(delta),x*np.sin(delta)]) + c

def exact(q, delta, ordering, t23, energy=E):
    if not (0<q<1):
        raise ValueError('q=sin^2(2theta13) must be in (0,1)')
    U = base.mixing(T12,np.arcsin(np.sqrt(q))/2,t23,delta)
    probabilities=[]
    for anti in [False,True]:
        V = U.conj() if anti else U
        M = V@np.diag([0,D21,ordering*ABS_D31])@V.conj().T
        M += np.diag([1.52e-4*ETA*energy*(-1 if anti else 1),0,0])
        values,W = np.linalg.eigh(M)
        S = (W*np.exp(-1j*2*1.27*L/energy*values))@W.conj().T
        assert np.max(abs(S.conj().T@S-np.eye(3)))<1e-12
        probabilities.append(float(abs(S[0,1])**2))
    return np.array(probabilities)

def canonical(delta):
    d=float(delta%(2*np.pi))
    return 0.0 if min(d,2*np.pi-d)<1e-9 else d

def candidates(target, ordering, t23):
    a,b,c=coefficients(ordering,t23)
    u0=np.linalg.solve(b,target-c)
    u1=np.linalg.solve(b,-a)
    roots=np.roots([u1@u1,2*u0@u1-1,u0@u0])
    results=[]
    for z in roots:
        if abs(z.imag)>1e-10 or z.real<=0:continue
        z=float(z.real);q=z/np.sin(t23)**2
        if not 0<q<.1:continue
        cdelta,sdelta=u0+u1*z
        d=canonical(np.arctan2(sdelta,cdelta))
        results.append((float(q),d))
    return results

def run():
    truth=dict(q=.01,delta=0.,ordering=1,t23=LOWER)
    pa=approx(**truth);pe=exact(**truth)
    solutions=[]
    for h in [1,-1]:
        for label,t23 in [('lower',LOWER),('upper',UPPER)]:
            for q,d in candidates(pa,h,t23):
                ar=float(np.max(abs(approx(q,d,h,t23)-pa)))
                fit=root(lambda z:(exact(float(np.exp(z[0])),float(z[1]),h,t23)-pe)/.01,[np.log(q),d],tol=1e-10)
                qe=float(np.exp(fit.x[0]));de=canonical(fit.x[1]);er=float(np.max(abs(exact(qe,de,h,t23)-pe)))
                assert 0<qe<.1 and ar<1e-10 and er<1e-9
                solutions.append(dict(ordering=h,octant=label,theta23_radians=t23,
                    approximate_q=q,approximate_delta_radians=d,approximate_residual=ar,
                    exact_q=qe,exact_delta_radians=de,exact_residual=er,
                    exact_residual_at_second_energy=float(np.max(abs(exact(qe,de,h,t23,.7)-exact(**truth,energy=.7))))))
    assert len(solutions)==8
    for i,a in enumerate(solutions):
        for b in solutions[i+1:]:
            if a['ordering']==b['ordering'] and a['octant']==b['octant']:
                distance=abs(a['exact_q']-b['exact_q'])+abs(np.exp(1j*a['exact_delta_radians'])-np.exp(1j*b['exact_delta_radians']))
                assert distance>1e-6
    counts={}
    for s in solutions:
        key=f"{'NO' if s['ordering']==1 else 'IO'}_{s['octant']}"
        counts[key]=counts.get(key,0)+1
    record=dict(scope='A constructed historical-model witness at one L/E; not an experimental fit or a literal published figure',
        assumptions=['three active neutrinos','constant density','only P_mu_e and Pbar_mu_e matched',
                     'theta12, dm21, abs(dm31), sin^2(2theta23) fixed as ideal external information',
                     'no additional disappearance-spectrum, reactor, or multi-energy constraints'],
        inputs=dict(L_km=L,E_GeV=E,eta=ETA,dm21_eV2=D21,abs_dm31_eV2=ABS_D31,
                    sin2_2theta12=.8,sin2_2theta23=.9,q_truth=.01,delta_truth=0.,
                    phase_constant=1.27,matter_constant=1.52e-4),
        approximate_target=pa.tolist(),exact_target=pe.tolist(),counts=counts,solutions=solutions,
        conclusion='Two distinct solutions per ordering/octant branch in both models, with separate targets; approximate roots refined against exact target, not claimed identical across models')
    (ROOT/'eightfold_scope_precheck.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    print('Unique roots:',len(solutions),'per branch:',counts)
    print('Largest exact probability residual:',max(s['exact_residual'] for s in solutions))
    print('Target approximate:',pa,'exact:',pe)

if __name__=='__main__':run()
