function [prior_m,prior_V] = Minnesota_SSBCVAR(Y,X,p,delta,lambda,theta,V_prior,T,M,N,irep)

sigma = zeros(M,1);
for i = 1:M
    yy = Y(:,i);    
    xx = [ones(T,1) X(:,1+irep:M:end)];
    beta_i = (xx'*xx)\(xx'*yy);
    sigma(i) = (yy - xx*beta_i)'*(yy - xx*beta_i)/(T-p-1);
end

% Prior hyperparameters are filled in here 
prior_m = zeros*ones(N+M,1);
prior_V = V_prior*ones(N+M,1);
for i = 1:p
    for j = 1:M
        if j == irep
            if i==1
               prior_m( 1 + (i-1)*M + j) = delta;
            end
            prior_V(1 + (i-1)*M + j) =   (lambda/(i^2)) * ( sigma(j)/sigma(irep) );
        else
            prior_V(1 + (i-1)*M + j) =   (lambda*theta/(i^2)) * ( sigma(j)/sigma(irep) );
        end
    end
end
