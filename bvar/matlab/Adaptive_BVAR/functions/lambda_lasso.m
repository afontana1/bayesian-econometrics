function [lambda] = lambda_lasso(Y,X,p,T,M,N,irep,l_min,l_max)

sigma = zeros(M,1);
for i = 1:M
    yy = Y(:,i);    
    xx = [ones(T,1) X(:,1+irep:M:end)];
    beta_i = (xx'*xx)\(xx'*yy);
    sigma(i) = (yy - xx*beta_i)'*(yy - xx*beta_i)/(T-p-1);
end

% Prior hyperparameters
if M<11
    theta = 100;
elseif M<21
    theta = 10;
elseif M<51
    theta = 1;
else
    theta = 0.1;
end
   
lambda = 0*ones(N+M,1);
for i = 1:p
    for j = 1:M
        if j == irep
            lambda(1 + (i-1)*M + j) =   l_min + (l_max - l_min)*exp( -  (1/i^2) * ( sigma(j)/sigma(irep) ));
        else
            lambda(1 + (i-1)*M + j) =   l_min + (l_max - l_min)*exp( -  (theta/i^2) * ( sigma(j)/sigma(irep) ));
        end
    end
end
