function [alphadraw] = stationarity_check(alphadraw,beta_mean,beta_var,p,plag,m)

% First take the vector alphadraw and create a matrix B of the companion (VAR(1)) form
By = zeros(p,p*plag);   
for ii = 1:plag                  
    By(:,(ii-1)*p+1:ii*p) = reshape(alphadraw((ii-1)*(p^2)+1:ii*(p^2),1),p,p)';
end
B = [By ; eye(p*(plag-1)) zeros(p*(plag-1),p)];
    
% Truncate to ensure stationarity   
ind = 1;   
while max(abs(eig(B)))>0.999   % Check the eigenvalues of B, if not stationary repeat many times until it is
    % Redraw alphadraw
    alphadraw = beta_mean + chol(beta_var)'*randn(m,1);
    % Create again B from alphadraw (so that we go back to "while" to chekc stationarity)
    By = zeros(p,p*plag);
    for ii = 1:plag                  
        By(:,(ii-1)*p+1:ii*p) = reshape(alphadraw((ii-1)*(p^2)+1:ii*(p^2),1),p,p)';
    end
    B = [By ; eye(p*(plag-1)) zeros(p*(plag-1),p)];
    % if we cycle in the "while" loop more than 1000, then we cannot find a stationary draw, just
    % exit the check and use the non-stationary draw (note: alternatively one can program to use the
    % draw accepted as stationary in the previous Gibbs iteration)
    if ind>1000
        disp('broke')
        break;       
    end
    ind = ind +1;
end   