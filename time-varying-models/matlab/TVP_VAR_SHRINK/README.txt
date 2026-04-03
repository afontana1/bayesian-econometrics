
In order to replicate Figures 1-3 in the paper just run the two main code files:
1) TVP_VAR_SHRINK.m :  This code implements all the different shrinkage cases described in the paper.
                       Choose "Qprior = 4;" (Line 39) for soft-thresholding; 
                       Choose "Qprior = 3;" (Line 39) for hard-thresholding

2) Hetero_TVP_VAR.m:   This is a simple TVP-VAR with heteroskedastic covariance matrices using typical priors.
                       For Primiceri (2005) training-sample prior choose "prior = 1;" (Line 54)
                       For Minnesota (Litterman) prior choose "prior = 2;" (Line 54)

--------------------------------------------------------------------------------------------------------------

Dimitris Korobilis,
University of Glasgow, Scotland
Dimitris.Korobilis@glasgow.ac.uk

