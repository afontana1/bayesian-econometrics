function [h2,Sig2] = drawSIGMAt(yhat,capAt,h2,Sig2,p,plag,T,rho1,rho2,SIGMA_0)

sigma_prmean = SIGMA_0.prmean;
sigma_prvar = SIGMA_0.prvar;

y2 = [];
for i = 1:T
    ytemps = capAt((i-1)*p+1:i*p,:)*yhat(:,i);
    y2 = [y2  (ytemps.^2)]; %#ok<AGROW>
end

Ytilde = log(y2 + 1e-6)';
for j=1:p
    [h2(:,j) , Sg2(:,j)] = SVRW2(Ytilde(:,j),h2(:,j),Sig2(j,1),sigma_prmean(j),sigma_prvar(j,j));   
end


% Draw state variances
e2 = h2(2:end,:) - h2(1:end-1,:);
S_1 = rho1 + T - plag - 1;
S_2 = rho2 + sum(e2.^2)';      
Sidraw = gamrnd(S_1./2,2./S_2);
Sig2 = 1./Sidraw;