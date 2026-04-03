function [Qdraw] = drawQshrinkageIG(Btdraw,tau2,p,plag,T,kappa1,kappa2)
% Draw Q using a shrinkage iGamma prior
    
% Now draw the covariance of B(t) which is called Qdraw
Btemp = Btdraw(:,2:T)' - Btdraw(:,1:T-1)';   
sse_2 = diag(Btemp'*Btemp);   
Q1 = 0.5*(T-1) + kappa1;
Q2 = 0.5*sse_2 + kappa2.*[ones(p,1) ; kron((1./(1:plag).^4)',ones(p*p,1))].*tau2;
Qdraw = diag(1./gamrnd(Q1,1./Q2));
Qdraw(Qdraw>1e-2) = 1e-2; % Restrict very large values of Q (i.e. use "reflective barriers")