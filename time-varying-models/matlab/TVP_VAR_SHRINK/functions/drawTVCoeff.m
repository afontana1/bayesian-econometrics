function [alphatdraw,Qdraw] = drawTVCoeff(y,Z,Ht,alphadraw,Qdraw,Qprior,tau2,kappa1,kappa2,m,p,plag,T)


% Remove from y the constant VAR-part, and use this as a new LHS variable to sample alpha[t] 
% using Carter and Kohn (1994)     
ya = zeros(p,T);   
for i = 1:T
    ya(:,i) = y(i,:)' - Z((i-1)*p+1:i*p,:)*alphadraw;
end

% Sample alpha[t] using Carter and Kohn (1994)
[alphatdraw,log_likB] = carter_kohn2(ya,Z,Ht,Qdraw,m,p,T,zeros(m,1),zeros(m,m));

if Qprior == 1
    % 1/ Draw (diagonal) Q using a simple inverse Gamma prior
    [Qdraw] = drawQsimpleIG(alphatdraw,p,plag,T,kappa1,kappa2);
elseif Qprior == 2
    % 2/ Draw (full) Q using a simple inverse Wishart prior
    [Qdraw] = drawQsimpleIW(alphatdraw,p,plag,T,kappa1,kappa2);
elseif Qprior == 3
    % 3/ Draw (diagonal) Q using hard thresholding inverse Gamma prior
    [Qdraw] = drawQshrinkageIG(alphatdraw,tau2,p,plag,T,kappa1,kappa2);
elseif Qprior == 4
    % 4/ Draw (full) Q using soft thresholding inverse Gamma prior
    [Qdraw] = drawQshrinkageIW(alphatdraw,tau2,p,plag,T,kappa1,kappa2);
else
    error('Wrong specification of Qprior')
end