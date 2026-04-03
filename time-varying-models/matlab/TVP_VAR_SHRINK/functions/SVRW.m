%% univariate stochastic volatility
%% with random walk transition eq

function [h S] = SVRW(Ystar,h,sig,Vh)

T = length(h);
%% normal mixture
pi = [0.0073 .10556 .00002 .04395 .34001 .24566 .2575];
mi = [-10.12999 -3.97281 -8.56686 2.77786 .61942 1.79518 -1.08819] - 1.2704;  %% means already adjusted!! %%
sigi = [5.79596 2.61369 5.17950 .16735 .64009 .34023 1.26261];
sqrtsigi = sqrt(sigi);

%% sample S from a 7-point distrete distribution
temprand = rand(T,1);
q = repmat(pi,T,1).*normpdf(repmat(Ystar,1,7),repmat(h,1,7)+repmat(mi,T,1), repmat(sqrtsigi,T,1));
q = q./repmat(sum(q,2),1,7);
S = 7 - sum(repmat(temprand,1,7)<cumsum(q,2),2)+1;
   
%% sample h
% y^* = h + d + \epison, \epison \sim N(0,\Omega),
% Hh = \alpha + \nu, \nu \ sim N(0,S),
% where d_t = Ez_t, \Omega = diag(\omega_1,\ldots,\omega_n), 
% \omega_t = var z_t, S = diag(Dh/(1-\phi^2), sig, \ldots, sig)
id1 = 1:T;
id2 = 2:T;
id3 = 1:T-1;
Hh =  sparse([id1 id2],[id1 id3], [ones(1,T) -ones(1,T-1)]);
invSh = spdiags([1/Vh; 1/sig*ones(T-1,1)],0,T,T);
dconst = mi(S)'; invOmega = spdiags(1./sigi(S)',0,T,T);
Kh = Hh'*invSh*Hh;
Ph = Kh + invOmega;
Ch = chol(Ph);
hhat = Ch\(Ch'\(invOmega*(Ystar-dconst)));
h = hhat + Ch\randn(T,1);

