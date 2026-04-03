function [Qdraw] = drawQshrinkageIW(Btdraw,tau2,p,plag,T,kappa1,kappa2)
% Draw Q using a shrinkage iGamma prior
    
% Now draw the covariance of B(t) which is called Qdraw
Btemp = Btdraw(:,2:T)' - Btdraw(:,1:T-1)';   
sse_2 = Btemp'*Btemp;   
Q1 = (T-1) + kappa1;
Q2 = sse_2 + kappa2.*diag([ones(p,1) ; kron((1./(1:plag).^4)',ones(p*p,1))]).*diag(tau2);
Qdraw = iwishrnd(Q2,Q1);
