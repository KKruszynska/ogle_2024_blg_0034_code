### Import libraries
import numpy as np
import json

from pyLIMA.pyLIMASS import SourceLensProbabilities
from pyLIMA.toolbox.brightness_transformation import flux_to_magnitude

import matplotlib.pyplot as plt

# Posteriors from 

# USBL1 outer
# samples = np.load('../../modelling/modelling_with_pyLIMA_v2/samples_cut_USBL_USBL1_outer.npy')

# USBL1 inner
# samples = np.load('../../modelling/modelling_with_pyLIMA_v2/samples_cut_USBL_USBL1_inner.npy')

# USBL2 outer
# samples = np.load('../../modelling/modelling_with_pyLIMA_v2/samples_cut_USBL_USBL2_outer.npy')

# USBL2 inner
# samples = np.load('../../modelling/modelling_with_pyLIMA_v2/samples_cut_USBL_USBL2_inner.npy')

# FSBL1 outer
# samples = np.load('../../modelling/modelling_with_pyLIMA_v2/samples_cut_FSBL_FSBL1_outer.npy')

# FSBL1 inner
# samples = np.load('../../modelling/modelling_with_pyLIMA_v2/samples_cut_FSBL_FSBL1_inner.npy')

# FSBL2 outer
# samples = np.load('../../modelling/modelling_with_pyLIMA_v2/samples_cut_FSBL_FSBL2_outer.npy')

# FSBL2 inner
# samples = np.load('../../modelling/modelling_with_pyLIMA_v2/samples_cut_FSBL_FSBL2_inner.npy')


# settings
model_type = 'fsbl'
# model_type = 'usbl'

# solution = '1'
solution = '2'

# sim = 'inner'
sim = 'outer'

best_sol_fname = f"{model_type}{solution}_{sim}_final_trf.json"
print(best_sol_fname)

with open(best_sol_fname) as f:
    pars = json.load(f)
    
best_model = []
trf_errors = []
for i in range(17):
    best_model.append(pars["FitResults"]["best_model"][i])
    trf_errors.append(np.sqrt(pars["FitResults"]["covariance_matrix"][i][i]))

### create observables
# fsource_OGLE_I = samples[:, 9]
# ftotal_OGLE_I = samples[:, 10]
# fsource_Gaia_G = samples[:, 11]
# ftotal_Gaia_G = samples[:, 12]
# fsource_LCO_gp = samples[:, 13]
# ftotal_LCO_gp = samples[:, 14]
# fsource_LCO_ip = samples[:, 15]
# ftotal_LCO_ip = samples[:, 16]

# pien = samples[:, 7]
# piee = samples[:, 8]

# log_te = samples[:, 2]
# log_rho = samples[:, 3]

n_samples = 20000

fsource_OGLE_I = np.random.normal(best_model[9], trf_errors[9], n_samples)
ftotal_OGLE_I = np.random.normal(best_model[10], trf_errors[10], n_samples)
fsource_Gaia_G = np.random.normal(best_model[11], trf_errors[11], n_samples)
ftotal_Gaia_G = np.random.normal(best_model[12], trf_errors[12], n_samples)
fsource_LCO_gp = np.random.normal(best_model[13], trf_errors[13], n_samples)
ftotal_LCO_gp = np.random.normal(best_model[14], trf_errors[14], n_samples)
fsource_LCO_ip = np.random.normal(best_model[15], trf_errors[15], n_samples)
ftotal_LCO_ip = np.random.normal(best_model[16], trf_errors[16], n_samples)

pien = np.random.normal(best_model[7], trf_errors[7], n_samples)
piee = np.random.normal(best_model[8], trf_errors[8], n_samples)

log_te = np.random.normal(best_model[2], trf_errors[2], n_samples)
log_rho = np.random.normal(best_model[3], trf_errors[3], n_samples)

A_g_s = 1.91
e_A_g_s = 0.06

# From Wang&Chen 2019
coeff = 1.205
err_coeff = 0.010

A_v = A_g_s / coeff
err_A_v = np.sqrt((e_A_g_s / coeff)**2 + (A_g_s * err_coeff / coeff**2)**2)

# Av_samples = np.random.normal(A_v, err_A_v, len(samples))
Av_samples = np.random.normal(A_v, err_A_v, n_samples)

# From spectral analysis
# log_teff_s_samples = np.log10(np.random.normal(4900.0, 300.0, len(samples)))
# log_g_s_samples = np.random.normal(3.5, 0.5, len(samples))
# fe_s_samples = np.random.normal(-0.5, 0.5, len(samples))

log_teff_s_samples = np.log10(np.random.normal(4900.0, 300.0, n_samples))
log_g_s_samples = np.random.normal(3.5, 0.5, n_samples)
fe_s_samples = np.random.normal(-0.5, 0.5, n_samples)

# mags_source = {
#     'Gmag': flux_to_magnitude(fsource_Gaia_G)+np.random.normal(0,0.1,len(samples)),
#     'Imag': flux_to_magnitude(fsource_OGLE_I)+np.random.normal(0,0.1,len(samples)),
#     'gmag': flux_to_magnitude(fsource_LCO_gp)+np.random.normal(0,0.1,len(samples)),
#     'imag': flux_to_magnitude(fsource_LCO_ip)+np.random.normal(0,0.1,len(samples)),
# }

# mags_baseline = {
#     'Gmag': flux_to_magnitude(ftotal_Gaia_G)+np.random.normal(0,0.1,len(samples)),
#     'Imag': flux_to_magnitude(ftotal_OGLE_I)+np.random.normal(0,0.1,len(samples)),
#     'gmag': flux_to_magnitude(ftotal_LCO_gp)+np.random.normal(0,0.1,len(samples)),
#     'imag': flux_to_magnitude(ftotal_LCO_ip)+np.random.normal(0,0.1,len(samples)),
# }

mags_source = {
    'Gmag': flux_to_magnitude(fsource_Gaia_G)+np.random.normal(0,0.1,n_samples),
    'Imag': flux_to_magnitude(fsource_OGLE_I)+np.random.normal(0,0.1,n_samples),
    'gmag': flux_to_magnitude(fsource_LCO_gp)+np.random.normal(0,0.1,n_samples),
    'imag': flux_to_magnitude(fsource_LCO_ip)+np.random.normal(0,0.1,n_samples),
}

mags_baseline = {
    'Gmag': flux_to_magnitude(ftotal_Gaia_G)+np.random.normal(0,0.1,n_samples),
    'Imag': flux_to_magnitude(ftotal_OGLE_I)+np.random.normal(0,0.1,n_samples),
    'gmag': flux_to_magnitude(ftotal_LCO_gp)+np.random.normal(0,0.1,n_samples),
    'imag': flux_to_magnitude(ftotal_LCO_ip)+np.random.normal(0,0.1,n_samples),
}

obs = {
    'log10(t_E)': log_te,
    'log10(rho_s)': log_rho,
    'pi_EN': pien,
    'pi_EE': piee,
    'log10(Av_s)': np.log10(Av_samples),
    'mags_source': mags_source,
    'mags_baseline': mags_baseline,
    'log10(Teff_s)': log_teff_s_samples,
    'logg_s': log_g_s_samples,
    'Fe_s':  fe_s_samples,
}

### Create the pyLIMASS object

SLP = SourceLensProbabilities(obs,stellar_lens=True)

### Create the GM object
SLP.generate_GM()

### Restrict to Ds<15 kpc

SLP.bounds[1] = [0.0,15]
SLP.update_priors()

### Find maximum likelihood region

results = SLP.de(popsize=10)

### Check if model is plausible
metric = SLP.model_is_plausible(results['x'])
# breakpoint()

### Explore posterior with MCMC
seed = results['x']
sampler = SLP.mcmc([seed],n_chains=20000)
chain = sampler.get_chain()
chains=np.zeros((20000, 32, 17))
chains[:,:,:-1] = chain
chains[:,:,-1] = sampler.get_log_prob()

np.save(f'pylimass_{model_type}{solution}_{sim}_spec_best.npy', chains)
      
# plt.hist(chain[10000:,:,8].ravel())
# plt.axvspan(0.56-0.09,0.56+0.09,alpha=0.5,color='r')
# plt.xlabel(r'$M_L~[M_\odot]$')

# plt.figure()
# Dl = chain[:,:,1]*chain[:,:,9]
# plt.hist(Dl.ravel())
# plt.axvspan(3.04-0.33,3.04+0.33,alpha=0.5,color='r')
# plt.xlabel(r'$D_L~[kpc]$')

# plt.savefig('pyLIMASS_usbl_inner.png')
# plt.show()
### This concludes tutorial 6.