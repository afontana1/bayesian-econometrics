function [yyy] = pvarpred_ext(theta_update,SIGMA_NEW,index_cov,M,K,p,y_t,x_f,nfore,irep,KSI_ALL)


beta_full  = KSI_ALL*(theta_update);
Acov = eye(M); Acov(index_cov) = beta_full(K+1:end); Acov = Acov';
bbtemp = beta_full(M+1:K);  % get the draw of B(t) at time i=1,...,T  (exclude intercept)
splace = 0;
biga=0;
for ii = 1:p                           
    for iii = 1:M                      
        biga(iii,(ii-1)*M+1:ii*M) = bbtemp(splace+1:splace+M,1)';
        splace = splace + M;       
    end
end
beta_fore = [beta_full(1:M)' ; biga'];                   
beta_red_VAR = (Acov*beta_fore')';                   
sigma_red_VAR = (Acov\SIGMA_NEW)/Acov';
                    
chol_var_y = chol(sigma_red_VAR);

% Now create forecast for h=1
X_FORE = [1 y_t(irep,:) x_f(irep,1:M*(p-1))];
Y_hat = X_FORE*beta_red_VAR + randn(1,M)*chol_var_y;
% y_fore{ss,1}(1,:,k,sim) = Y_hat;
yyy(1,:) = Y_hat;
% Now do forecasts for h>1
for ii = 1:nfore-1
    if ii <= p   % if h<=p (number of lags)       
        X_new_temp = [1 Y_hat X_FORE(:,2:M*(p-ii)+1)];                    
        Y_temp = X_new_temp*beta_red_VAR + randn(1,M)*chol_var_y;                           
        Y_hat = [Y_temp, Y_hat];
    else  % if h>p (number of lags)    
        X_new_temp = [1 Y_hat(:,1:M*p)];                           
        Y_temp = X_new_temp*beta_red_VAR + randn(1,M)*chol_var_y;
        Y_hat = [Y_temp, Y_hat];
    end
    % This cell array saves the draws from all forecast   
    % horizons, from all model sizes.
%     y_fore{ss,1}(ii+1,:,k,sim) = Y_temp;
yyy(ii+1,:) = Y_temp;
end