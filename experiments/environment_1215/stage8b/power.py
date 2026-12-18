"""Illustrative exact paired-test power conditional on a hypothetical iid population."""
from scipy.stats import binom
import numpy as np
def power(n,good,bad):
    # K = number of changed outcomes. Conditional successes toward the
    # prespecified direction are binomial. Require 2-sided p <= .05 and >=5pp.
    k=np.arange(n+1)
    cutoff=binom.ppf(.025,k,.5)
    cutoff-=(binom.cdf(cutoff,k,.5)>.025)
    minwins=np.maximum(k-cutoff,np.ceil((k+0.05*n)/2))
    return binom.pmf(k,n,good+bad)@binom.sf(minwins-1,k,good/(good+bad))
for n in [35,39,100,213,300,400,500,600]:
    a,b=power(n,7/39,4/39),power(n,3/39,0)
    print(n,'3B,4B marginal power (%)',round(a*100,2),round(b*100,2))
