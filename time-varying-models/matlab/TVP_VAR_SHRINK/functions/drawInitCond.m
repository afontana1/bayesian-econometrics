function [alphadraw, beta_mean, beta_var] = drawInitCond(y,Z,alphatdraw,Ht,m,p,T,alpha_prmean,ialpha_prvar)   
% Draw initial condition for B(t)  
ZSZ = zeros(m,m);
ZSY = zeros(m,1);  
for i = 1:T
    zhat1 = Z((i-1)*p+1:i*p,:);
    yhat1 = y(i,:)' - zhat1*alphatdraw(:,i);
    gg = zhat1'/Ht(:,:,i);
    ZSZ = ZSZ + gg*zhat1;
    ZSY = ZSY + gg*yhat1;
end
beta_var = inv(ialpha_prvar + ZSZ);   
beta_mean = beta_var*(ialpha_prvar*alpha_prmean + ZSY);   
alphadraw = beta_mean + chol(beta_var)'*randn(m,1);