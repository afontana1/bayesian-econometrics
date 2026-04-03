function [beta,V,sigma,tv_probs] = VBVS(y,x,q,maxiter,delta,h0,g0)
% VBDVS Function to perform offline estimation of a time-varying parater regression, using the VBDVS algorithm
% =========================================================================================================================
% INPUT:
%          y   Dependent time series variable, with dimension Tx1
%          x   Predictor variables, with dimension Txp
%          q   Never apply DVS prior on the first q predictors (typically intercept and own AR coefficients). If you want
%              to impose shrinkage on all p predictors then simply set q=0
%    maxiter   Maximum number of iterations, in case of no convergence of ELBO
%      delta   Smoothing factor for volatility estimation
% =========================================================================================================================
% OUTPUT:
%       beta   Time varying regression coefficients, Txp matrix of posterior mean estimates
%          V   Variance of beta, array of dimensions pxpxT
%    sigma_t   Time-varying (stochastic) volatility estimates
%   tv_probs   Vector of (time-varying) posterior selection probabilities, in case you select variable selection 
%              This is a Txp matrix, with elements probabilites between 0-1 indicating the probability that the 
%              respective elements of beta are "important" or not 
% =========================================================================================================================  
[T,p] = size(x);
Tp        = T*p;   
H         = speye(Tp,Tp) - sparse(p+1:Tp,1:(T-1)*p,ones(1,(T-1)*p),Tp,Tp);
Hinv      = speye(Tp)/H;
X         = SURform(x)*Hinv;

% Prior on betaD ~ N(0,V)
c = 1;
V = c*speye(Tp);
iV = (1/c)*speye(Tp);


gt = ones(T,p);  %g0 = 1;
ht = ones(T,p);  %h0 = 12;  
tau_1 = gt./ht;
cons = (0.01)^2;
tau_0 = cons*tau_1;
pi0 = 0.1*ones(T,1);
tv_probs = ones(T,p);


% sigma_t ~ Gamma(at,bt)
at = ones(T,1);  a0 = 1e-2;
bt = ones(T,1);  b0 = 1e-2;

% Initialize vectors
sigma_t = 0.00001*ones(T,1);
lambda_t = 0.1*ones(Tp,1);

Threshold = 1.0e-4;
F_new     = 0;
F_old     = 1;
kappa     = 1;
offset    = .0015;

format bank;
fprintf('Now you are running VBVS')
fprintf('\n')
fprintf('Iteration 0000')
while kappa < maxiter && abs((F_new - F_old)) > Threshold
    % Print iterations   
    if mod(kappa,10) == 0
        fprintf('%c%c%c%c%c%c%c%c%c%c%c%c%c%c%s%4d',8,8,8,8,8,8,8,8,8,8,8,8,8,8,'Iteration ',kappa)
    end
    
    % ==================| Update betaD
    s  = spdiags(1./sqrt(sigma_t),0,T,T); % matrix of inverse standard deviations
    Xs = s*X;
    ys = s*y;
    U = bsxfun(@times,lambda_t,Xs');
    v_star = ((Xs*U) + eye(T))\ys;
    mb     = U*v_star;
    
    %Vb = speye(Tp)/(Xs'*Xs + iV);    % Posterior variance
    %mb = Vb*(Xs'*ys);                 % Posterior mean
             
    mbmat = reshape(mb,p,T)';
    mbmat = cumsum(mbmat);    
    Vbmat = zeros(p,p,T);
%     for t = 1:T
%         Vbmat(:,:,t) = Vb((t-1)*p+1:t*p,(t-1)*p+1:t*p);
%     end
    
    % ==================| Update V
    for t = 1:T
        gt(t,:)     = g0 + 0.5;
        ht(t,:)     = h0 + (mb((t-1)*p+1:t*p).^2)./2;
        tau_1(t,:)  = ht(t,:)./gt(t,:);
        tau_0(t,:)  = cons*tau_1(t,:);
        l_0         = lnormpdf(mb((t-1)*p+1:t*p),zeros(p,1),sqrt(tau_0(t,:))') + 1e-20;
        l_1         = lnormpdf(mb((t-1)*p+1:t*p),zeros(p,1),sqrt(tau_1(t,:))') + 1e-20;
        gamma       = 1./( 1 + ((1-pi0(t))./pi0(t)).* exp(l_0 - l_1) );   
        pi0(t)        = (1 + sum(gamma==1))/(2+p);
        tv_probs(t,:) = gamma; 
        %iV((t-1)*p+1:t*p,(t-1)*p+1:t*p) = spdiags(1./(((1-gamma).^2).*tau_0(t,:)' + (gamma.^2).*tau_1(t,:)'),0,p,p);%spdiags(((1-gamma).^2).*(1./tau_0(t,:))' + (gamma.^2).*(1./tau_1(t,:))',0,p,p);
        lambda_t((t-1)*p+1:t*p,:)  = (((1-gamma).^2).*tau_0(t,:)' + (gamma.^2).*tau_1(t,:)');
        lambda_t(t,1:q) = 0;
    end
    
    % ==================| Update sigma_t
    % Filter volatilities
    s_tinv = zeros(T,1);
    for t = 1:T           
        temp = x(t,:)*( mbmat(t,:)'*mbmat(t,:) + Vbmat(:,:,t) )*x(t,:)' - 2*x(t,:)*mbmat(t,:)'*y(t,:) + (1 + offset)*y(t,:)*y(t,:)';
        if t == 1
            at(t,:) = a0 + 0.5;
            bt(t,:) = b0 + temp/2;
        else
            at(t,:) = delta*at(t-1,:) + 0.5;
            bt(t,:) = delta*bt(t-1,:) + temp/2;
        end
        s_tinv(t,:) = at(t,:)./bt(t,:);
    end
    % Smooth volatilities
    phi = zeros(T,1); phi(T,:) = at(T,:)./bt(T,:);
    for t=T-1:-1:1
        phi(t,:) = (1-delta)*s_tinv(t,:) + delta*phi(t+1,:);
    end
    sigma_t = 1./phi;

    kappa = kappa + 1;
    
    % Get ELBO and go to the next iteration
    F_old = F_new;
    F_new = norm(lnormpdf(y,sum(x.*mbmat,2),sigma_t)) - sum(klgamma(gt,ht,g0,h0));
    
end
fprintf('%c%c%c%c%c%c%c%c%c%c%c%c%c%c',8,8,8,8,8,8,8,8,8,8,8,8,8,8)
disp(kappa)
beta = mbmat;
sigma = sigma_t;

end

function [kl] = klgamma(pa,pb,qa,qb)

n = max([size(pb,2) size(pa,2)]);

if size(pa,2) == 1, pa = pa*ones(1,n); end
if size(pb,2) == 1, pb = pb*ones(1,n); end
qa = qa*ones(1,n); qb = qb*ones(1,n);

kl = sum( pa.*log(pb)-gammaln(pa) ...
         -qa.*log(qb)+gammaln(qa) ...
	 +(pa-qa).*(psi(pa)-log(pb)) ...
	 -(pb-qb).*pa./pb ,2);
end


function y = lnormpdf(x,mu,sigma)

if nargin<1
    error(message('stats:normpdf:TooFewInputs'));
end
if nargin < 2
    mu = 0;
end
if nargin < 3
    sigma = 1;
end

% Return NaN for out of range parameters.
sigma(sigma <= 0) = NaN;

try
    y = log(1./(sqrt(2*pi) .* sigma)) + (-0.5 * ((x - mu)./sigma).^2);
catch
    error(message('stats:normpdf:InputSizeMismatch'));
end

end
