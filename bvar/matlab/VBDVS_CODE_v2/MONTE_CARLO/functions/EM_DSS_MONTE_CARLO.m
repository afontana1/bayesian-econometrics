function [beta,theta,pstar] = EM_DSS_MONTE_CARLO(y,X,phi0,phi1,lambda11,lambda0,start,epsilon,Theta)
% Dynamic Spike-and-Slab Prior (Rockova & McAlinn, 2017):
%  inputs:
%    y: target time series data from t=1:T
%    X: Txp matrix of covariates t=1:T
%    phi0: scalar of state-space mean
%    phi1: scalar of state-space scale (shouls be (0,|1|]) 
%    lambda11: scalar of slab variance
%    lambda0: scalar of spike variance
%    start: Txp matrix of initial inclusion indicators t=1:T
%    epsilon: scalar of EM threshold
%    Theta: scalar of Theta
%  outputs:
%    beta: Txp matrix of posterior mode of regression coefficeints
%    theta: Txp matrix of posterior mixing weights of coefficeints
%    pstar: Txp matrix of inclusion probablities
%
%  ? 2017, Kenichiro McAlinn, All rights reserved.

[T,p] = size(X);
beta = start;
beta_new = beta;
eps = epsilon+1;
beta0 = zeros(p,1);
beta0_new = beta0;
pstar = ones(p,T+1)*0.5;
theta = ones(p,T)*0.5;
lambda1 = lambda11;
niter = 1;
disp('Now you are running EM_DSS')
while(eps>epsilon && niter<200)
    for i=1:T
        for j=1:p
            z = (y(i)-X(i,[1:j-1 j+1:end])*beta([1:j-1 j+1:end],i));
            
            if i>1
                previous = beta(j,i-1);
            else
                previous = beta0(j);
            end
            
            if i<T
                future = beta(j,i+1);
            else
                future = 0.98*beta(j,i);
            end
            
            reg = X(i,j);
            pstar(j,i) = pstar_cond(beta(j,i),previous,phi0,phi1,theta(j,i),lambda1,lambda0);
            
            if i<T+1
                sh = shrink_extra(beta(j,i),future,phi0,phi1,Theta,lambda1,lambda0,1);
                sigmasq = 1/(reg^2+pstar(j,i)/lambda1+phi1^2*pstar(j,i+1)/lambda1+(1-phi1^2)/lambda1*sh);
                mu = sigmasq*(phi1*pstar(j,i)*previous/lambda1+phi1*pstar(j,i+1)*future/lambda1+reg*z);
                shrink1 = sigmasq*sh*lambda0;
                shrink2 = -1*sigmasq*sh*lambda0;
            else
                sigmasq = 1/(reg^2+pstar(j,i)/lambda1);
                mu = sigmasq*(phi1*pstar(j,i)*previous/lambda1+reg*z);
                shrink1 = 0;
                shrink2 = 0;
            end

            shrink = sigmasq*(1-pstar(j,i))*lambda0;
            beta(j,i) = 0;
            
            if mu>(shrink-shrink1)
                beta(j,i) = mu-shrink+shrink1;
            end
            
            if mu<(-shrink-shrink2)
                beta(j,i) = mu+shrink+shrink2;
            end

            theta(j,i) = p_star_stat(previous,phi0,phi1,Theta,lambda1,lambda0);            
        end

    end
    
    
    for j=1:p
        pstar0 = p_star_stat(beta0(j),phi0,phi1,Theta,lambda1,lambda0);
        zz = pstar0*(1-phi1^2)/lambda1+pstar(j,1)*phi1^2/lambda1;
        z = pstar0*phi0*(1+phi1)/lambda1+pstar(j,1)*phi1*beta(j,1)/lambda1;
        z = z/zz;
        shrink = (1-pstar(j,1))*lambda0/zz;
        beta0(j) = 0;
        
        if z>shrink
            beta0(j) = z-shrink;
        end
        
        if z<-shrink
            beta0(j) = z+shrink;
        end
    end
    
    eps = sum(sum((beta_new-beta).^2+repmat((beta0_new-beta0).^2,1,T)));
    beta_new = beta;
    beta0_new = beta0;
    niter = niter+1;
% disp(eps)
end

beta = beta';
end

function p = laplace(x,lambda0)
p = lambda0/2*exp(-abs(x)*lambda0);
end

function p = p_star_stat(x,phi0,phi1,Theta,lambda1,lambda0)
p = 1/(1+(1-Theta)/Theta*laplace(x,lambda0)/normpdf(x,phi0/(1-phi1),sqrt(lambda1/(1-phi1^2))));
end

function p = pstar_cond(x,previous,phi0,phi1,theta,lambda1,lambda0)
mu = phi0+phi1*previous;
num = theta*normpdf(x,mu,sqrt(lambda1));
den = (1-theta)*laplace(x,lambda0);
p = num/(num+den);
end

function p = shrink_extra(x,future,phi0,phi1,Theta,lambda1,lambda0,plus)
theta_k = p_star_stat(x,phi0,phi1,Theta,lambda1,lambda0);
pstar = pstar_cond(future,x,phi0,phi1,theta_k,lambda1,lambda0);

if plus==1
    der1 = lambda0;
else
    der1 = -1*lambda0;
end

p = (pstar*(1-theta_k)-(1-pstar)*theta_k);
end
