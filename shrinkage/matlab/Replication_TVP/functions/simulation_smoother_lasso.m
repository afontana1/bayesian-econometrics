function [ smoothed_states ] = simulation_smoother_lasso( y, k, T, F, Q, X, Constant, obs_variance )
% [ filtered_state, smoothed_states] = simulation_smoother_lasso( y, k, T, F, Q, Z, Constant, sigma2);

Fmean = zeros(k, 1) ; Fvariance = Q ;
v_t = zeros(1, T); F_t = zeros( 1, T); L_t = zeros(k, k*T );
%filtered_states = zeros(1, T);

% Kalman filter forward pass
for j = 1:T
    % Prediction (time-update) ===============================================
    prediction_mean = ( F * Fmean ) ;
    prediction_var = (F * (Fvariance) * (transpose(F))) + Q ;
        
    likelihood_mean = ( Constant(j, 1) ) + ( X(j, :) * prediction_mean ); 
    v_t(1,j) = ( y(j,1) - likelihood_mean );
        
    likelihood_var = (X(j, :) * prediction_var * (transpose(X(j, :) ))) + obs_variance; 
    F_t(1, j) = likelihood_var;    
   
    % Filtering (observation-update)  ===========================================          
    KG = (prediction_var * (transpose(X(j, :)))) ./ (likelihood_var) ; 
    L_t(: , ((k*j)-(k-1)):(k*j) ) = F * ( eye(k) - ( KG * X(j, :) )  );
        
    Fmean = prediction_mean + (KG * v_t(1,j) );
    Fvariance = (eye(k) - ( KG * X(j, :) ) ) * prediction_var;
end

% error smoothing backwards recursion
r = zeros(k, 1); N = zeros(k, k); 
smoothed_error = zeros( k , T);

for j = T:-1:1
    C = Q - (Q * N * Q');
    d = ((chol(C))' * randn(k , 1));   
    smoothed_error(:, j) = d + ( Q * r ) ;    
    W = ( (L_t(:, ((k*j)-(k-1)):(k*j))') * N *  Q' ) ;    
    r = ( ( v_t(1,j) * X(j, :)') / F_t(1, j)) + ( (L_t(:, ((k*j)-(k-1)):(k*j))') * r ) - ( W * (C\d) ) ;     
    N = ( ( X(j, :)' * X(j, :) ) / F_t(1, j) ) + ( (L_t(:, ((k*j)-(k-1)):(k*j))') * N * (L_t(:, ((k*j)-(k-1)):(k*j))) ) + (W * ( C\W') );    
end

lastN = N; lastR = r;
% state smoothing final forward pass.
smoothed_states = zeros( T, k );

x = F * zeros(k, 1 );
pred_var = ( F * Q  * F') + Q ;
C = pred_var - ( pred_var * lastN* pred_var );
d = transpose( randn( 1, k)* (chol(C)) ) ;
x = x + (d + (pred_var*lastR ));

for i = 1:T
     x = (F * x) + ( smoothed_error(: , i )) ;
     smoothed_states( i, : ) = x';
     %filtered_states(1,i) = ( X(i, :) * x ) ;  
end

