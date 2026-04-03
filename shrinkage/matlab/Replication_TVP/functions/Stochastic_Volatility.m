        %% STEP VII: Now update stochastic volatility in the measurement
        % equation (volatility of inflation)
        yss = log(e.^2 + 1e-6);
        
        %First draw volatilities conditional on sdraw   
        vart = zeros(T,1);
        yss1 = zeros(T,1);
        for i = 1:T           
            imix = statedrawS(i,1);
            vart(i,1) = u2_s(imix);
            yss1(i,1) = yss(i,1) - m_s(imix) + 1.2704;
        end
        
        % Draw the measurement error volatility using CK
        [Sigtdraw,log_lik3] = carter_kohn(yss1',Zs,vart,Wdraw,1,1,T,sigma_prmean,sigma_prvar);
    
        % Next draw statedraw (chi square approximation mixture component)   
        % conditional on Sigtdraw       
        for i = 1:T
            for j = 1:numel(m_s)
                temp1= (1/sqrt(2*pi*u2_s(j)))*exp(-.5*(((yss(i,1) - Sigtdraw(i,1) - m_s(j) + 1.2704)^2)/u2_s(j)));
                prwS(j,1) = q_s(j,1)*temp1;       
            end
            prwS = prwS./sum(prwS);
            cprwS = cumsum(prwS);       
            trand = rand(1,1);
            if trand < cprwS(1,1); imix=1;
            elseif trand < cprwS(2,1), imixS=2;
            elseif trand < cprwS(3,1), imixS=3;
            elseif trand < cprwS(4,1), imixS=4;
            elseif trand < cprwS(5,1), imixS=5;
            elseif trand < cprwS(6,1), imixS=6;
            else imixS=7; 
            end
            statedrawS(i,1)=imixS;
        end
        
        sigtS = exp(Sigtdraw);
        
        Sigttemp = Sigtdraw(2:T,:) - Sigtdraw(1:T-1,:);   
        sse_2 = 0;
        for i = 1:T-1
            sse_2 = sse_2 + Sigttemp(i,:)'*Sigttemp(i,:);   
        end
                
        % Draw the variance of the meaasurement error stochastic volatility
        W = 0.5*sse_2 + W_prmean;
        Winvdraw = gamrnd(W_prvar+.5*t,1/W);
        Wdraw = inv(Winvdraw);

        