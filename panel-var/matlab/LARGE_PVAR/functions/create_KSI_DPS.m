function [KSI_ALL,K_state] = create_KSI_DPS(N,G,p,KSI_option)

% loadings matrices for time-varying coefficients
% based on Canova and Ciccarelli (2013), page 22
K = N*G + (N*G)^2;
K2 = N*G + p*(N*G)^2;
nfac = N*G;
KSI_1 = zeros(K-N*G,N*G);
for i = 1:nfac
   KSI_1((i-1)*N*G+1:i*N*G,i)=1;   % Common factor for coefficients of each of the NG VAR eqs.
end
i_vec = zeros(N*G,N);
for i = 1:N
    i_vec((i-1)*G+1:i*G,i) = 1;
end
j_vec = zeros(N*G,G);
for j = 1:G
   j_vec(j:G:end,j) = 1; 
end
KSI_2 = zeros(K-N*G,N);
for i = 1:N
   KSI_2((i-1)*N*G*G+1:i*N*G*G,i) = repmat(i_vec(:,i),G,1); 
end
index_vec = zeros(N*G*G,G);
for j = 1:G
   index_vec((j-1)*N*G+1:j*N*G,j) = j_vec(:,j);
end
KSI_6 = zeros(K-N*G,G);
for ii = 1:G
   KSI_6((N*G+1)*(ii-1)+1:N*G*G+G:N*G*N*G,ii) = 1;
end

KSI_8 = zeros(K-N*G,N*G);
counter = 0;
for ii = 1:G
   index = (N*G+1)*(ii-1)+1:N*G*G+G:N*G*N*G;
   for jj = 1:N
       counter  = counter + 1;
       KSI_8(index(jj),counter) = 1;
   end
end


KSI_3 = zeros(K-N*G,G);
KSI_3 = repmat(index_vec,N,1);

% Augment to account for intercepts, and p lags
% KSI_1 = [zeros(N*G,N*G); KSI_1];            % Common factor on each of the NG VAR equations
KSI_2 = [zeros(N*G,N); repmat(KSI_2,p,1)];              % Common factor for coefficients of each country (N)
KSI_3 = [zeros(N*G,G); repmat(KSI_3,p,1)];              % Common factor for coefficients of each variable (G)
KSI_4 = [zeros(N*G,1) ; ones(K2-N*G,1)];                 % Common factor for ALL VAR coefficients, not intercepts
KSI_5 = zeros(K2,N*G); KSI_5(1:N*G,1:N*G) = eye(N*G);    % One parameter for each intercept term
% KSI_7 = zeros(K,1); KSI_7(1:N*G,1) = 1;               % Common factor for intercepts
KSI_6 = [zeros(N*G,G); repmat(KSI_6,p,1)];                        % Common factor on G own lags

% KSI_8 = [zeros(N*G,N*G); KSI_8];            

if KSI_option == 1
    KSI_ALL = [KSI_5, KSI_2, KSI_3, KSI_4,KSI_6];
elseif KSI_option == 2
    for i=1:N; z{i} = ones(G,G); end; 
    F = blkdiag(z{:});
    F(F==0)=-999;
    KSI_temp = F(:);
    KSI_temp(KSI_temp==-999)=0;
    % KSI_temp has all 1s in a single vector, now put them in matrix with
    % one column for each one
    nn = length(KSI_temp(KSI_temp==1));
    KSI_1 = zeros(size(KSI_temp,1),nn);
    jj = [find(KSI_temp==1), (1:nn)'];
    for i = 1:nn
       KSI_1(jj(i,1),jj(i,2)) = 1; 
    end
    for i=1:p; zz{i} = KSI_1; end
    KSI_1 = blkdiag(zz{:});
    KSI_1 = [zeros(N*G,size(KSI_1,2)); KSI_1];
    KSI_2 = zeros(K2,N*G); KSI_2(1:N*G,1:N*G) = eye(N*G);
    
    KSI_ALL = [KSI_2,KSI_1];
end
K_state = size(KSI_ALL,2);