'''
Fast copies of the functions of fcts_snowpackflow.py that the fast resingledomain
(re_snowpack_fast.py) uses. Each copy must give the same results as the
function in fcts_snowpackflow.py bit for bit. fcts_snowpackflow.py stays
unchanged, as the reference for that check.
'''
import numpy as np
from constants import *
from fcts_snowpackflow import Msatexcess
from fcts_snowpackflow import Psatexcess

def Mrefreezing(dz,zstep,rho,grain,Tz,Mthetar_old,Mlwc,lwc_min_fr,Ptheta,PeffSat,Plwc,h_e,bigF,mu,crtn_theta,rhoimp,totrefrozen_lwc,refrozenlay,totrunoff,alpha_vG,n_vG,m_vG,Sc,Ksat):
    ''' 
    Proceed to refreezing according to cold content of every layer.
    Adjust porosity and hydraulic properties accordingly.
    Verify that we don't oversaturate PFdom. If so, we call for Psatexcess

    alpha_vG, n_vG, m_vG, Sc and Ksat are the values for the input rho. They are
    recomputed only in the layers where rho changes; the other layers keep
    their values, which equal a recomputation bit for bit.
    '''
    rho_old = rho
    
    ### Layers mass ###
    mass = rho*dz
    
    ### Calculate the refreezing potential in every layer ###
    cold_content            = CP_I * mass * (T_MELT - Tz) # cold content of each box, i.e. how much heat to bring it to 273K [J]
    cold_content_sum        = cold_content.cumsum(axis=0) # cumulative cold content, starting from the surface [J]
    refreeze_mass_pot       = cold_content / LF_I # how much mass of the meltwater could be refrozen due to cold content [kg]
    refreeze_mass_pot       = np.maximum(refreeze_mass_pot,0.)
    refreeze_mass_pot_sum   = refreeze_mass_pot.cumsum(axis=0) # cumulative amount of meltwater that can be refrozen due to cold content [kg]
    rho_pot                 = (mass + refreeze_mass_pot) / dz # density value of the boxes if the refreezemass refroze [kg/m3]
    porosity_pot            = 1 - rho_pot / RHO_I # porosity value of the boxes if the refreezemass refroze [/]
    porespace_vol_pot       = porosity_pot * dz # pore space of the boxes if the refreezemass refroze [m]
    
    refreeze_vol_pot        = refreeze_mass_pot/1000. # how much meters of the meltwater could be refrozen due to cold content [m]
    refreeze_vol_pot_sum    = refreeze_vol_pot.cumsum(axis=0) # cumulative amount of meltwater that can be refrozen due to cold content [m]
    
    ### Refreezing process ###
    refrozen_vol = np.minimum(np.maximum((Mlwc-lwc_min_fr),0),refreeze_vol_pot) # Volume of water refrozen [mWE]
    
    porlimit = np.zeros_like(refreeze_mass_pot) # Now we want to avoid exceeding RHO_I <-> reaching negative porosity
    excrefr = np.where(porosity_pot<0)[0] # Spot where this might happen
    if np.any(refrozen_vol < 0):
        print('Negative refrozen_vol before excrefr')
    for ii in excrefr:
        porlimit[ii] = 1e-3*((RHO_I)*dz[ii]-mass[ii]) # [mWE] limit of possible refreeze due to pore space availability, safety margin provided by min value for porosity_refr
        if porlimit[ii] < refrozen_vol[ii]: # If cold content and available LWC are to make the layer exceed RHO_I-1e-3
            refrozen_vol[ii] = min(refrozen_vol[ii],porlimit[ii]) # we limit the volume we will refreeze
            if refrozen_vol[ii] < 0:
                print('Error due to a negative refrozen_vol')
            #refrozen_vol[ii] = min(refrozen_vol[ii],0.)
    if np.any(refrozen_vol < 0):
        print('Negative refrozen_vol after excrefr')
    
    refrozen_mass = 1000*refrozen_vol # Corresponding mass of water refrozen [kg]
    Mlwc = Mlwc-refrozen_vol # New value of lwc [m]
    refreeze_vol_pot = refreeze_vol_pot-refrozen_vol # what can still be refrozen after the refreezing (!=0 if lwc is limiting factor) [m]
    refreeze_mass_pot = 1000*refreeze_vol_pot # what can still be refrozen after the refreezing (!=0 if lwc is limiting factor) [kg]
    cold_content = refreeze_mass_pot*LF_I # remaining cold content [J]
    
    totrefrozen_lwc += np.sum(refrozen_vol) # [mWE]
    refrozenlay += refrozen_vol # [mWE]
    
    lat_heat = refrozen_mass*LF_I # latent heat released in every layer [J]
    if np.any(refrozen_mass < 0):
                print('Error due to a negative refrozen_mass')
    mass = mass + refrozen_mass # new mass: we added the mass of refrozen water
    Tz = T_MELT - cold_content/(CP_I*mass) # the remaining cold content is equivalent to the energy to raise new mass from new Tz until T_MELT [K]
    rho = mass/dz
    Mtheta = Mlwc/dz
    
    ### Calculate pore space available in every layer --> water content at saturation 
    porosity           = 1 - rho/RHO_I # Definition of porosity [/]
    porespace_vol      = porosity * dz # Pore space of each layer [m]
    porosity_refr      = porosity*RHO_I/RHO_W_KGM # space available for liq water volume once refrozen, Wever 2014 (9) [/]
    #test
    #porosity_refr      = np.maximum(porosity_refr,1e-4) # allow space for minimum water content required in both domains for numerical stability, 1e-4 is equivalent to 916.9 density
    porosity_refr      = np.maximum(porosity_refr,17e-3) # allow space for minimum water content required in both domains for numerical stability, 17e-3 is equivalent to 900.0 density
    porespace_refr_vol = porosity_refr*dz # Available pore space of each layer [m]
    
    ### Re-execute all necessary calculations ###
    theta_sat = porosity_refr # value of volumetric water content in saturated conditions [/]
    rho_changed = np.nonzero(rho != rho_old)[0] # layers where rho changed (bit for bit), only these need new hydraulic properties
    alpha_vG, n_vG, m_vG, Sc, Ksat = alpha_vG.copy(), n_vG.copy(), m_vG.copy(), Sc.copy(), Ksat.copy()
    if len(rho_changed) > 0:
        rhoc   = rho[rho_changed]
        grainc = grain[rho_changed]
        alpha_vG[rho_changed] = 4.4e6*(rhoc/(2*grainc))**(-0.98) # Hirashima 2014 (5) ; typical value ~35.0 
        n_vG[rho_changed]     = 1 + 2.7e-3*(rhoc/(2*grainc))**(0.61) # Hirashima 2014 (6) ; typical value ~4.0
        m_vG[rho_changed]     = 1 - 1/n_vG[rho_changed] # Wever 2014 (8) ; typical value ~0.75
        Sc[rho_changed]    = (1 + (alpha_vG[rho_changed]*h_e)**n_vG[rho_changed])**(-m_vG[rho_changed]) #Saturation at cut-off point [/], see Ippisch et al., 2006 eq(11)
        Ksat[rho_changed] = RHO_W_KGM*GRAVITY/mu * 3.0*(grainc)**2*np.exp(-0.013*rhoc) # Hydraulic conductivity at saturation (>0) [m s-1], Formula of Calonne et al. 2012, see Wever 2015 (7) and D'Amboise 2017 (10)
    
    Mtheta_sat = (1-bigF)*theta_sat
    Ptheta_sat = bigF*theta_sat
    
    if np.any(Mtheta > Mtheta_sat): # If any saturation exceeds maximal saturation, we have to proceed to a redistribution of water
        Mtheta,Mthetar,MeffSat,Mlwc,totrunoff = Msatexcess(dz,rho,Mtheta,Mtheta_sat,crtn_theta,rhoimp,totrunoff) # could happen if water left in a layer that reached RHO_I-1e-3
    
    ## Update of Mthetar as in Wever 2014 ##
    Mthetar = np.minimum((np.ones_like(Mtheta)*0.02),0.9*Mtheta) # residual water content [/]
    ## Update of effSat and head ##
    MeffSat = (Mtheta-Mthetar)/(Mtheta_sat-Mthetar)
    Mhead  = -1*1/alpha_vG * ((Sc * MeffSat)**(-1/m_vG)-1)**(1/n_vG) # [m] Wever 2014 (3)


    PeffSat = Ptheta/Ptheta_sat # This might have change as theta_sat has been decreased (but not Mtheta_we) -> Ptheta_sat decreased
    # Ptheta_sat decreased -> PeffSat increased -> We might have oversaturated PF domain ! I think this would be really rare but implemented just in case.
    if np.any(PeffSat>1):
        #print('sum(Plwc) before Psatexcess:',sum(Plwc))
        Ptheta,PeffSat,Plwc,totrunoff = Psatexcess(dz,rho,Ptheta,Ptheta_sat,crtn_theta,rhoimp,totrunoff)
        #print('sum(Plwc) after Psatexcess:',sum(Plwc))
            
    return rho,Tz,Mhead,Mtheta,Mthetar,MeffSat,Mlwc,Mtheta_sat,Ptheta,PeffSat,Plwc,Ptheta_sat,Ksat,theta_sat,alpha_vG,n_vG,m_vG,Sc,totrefrozen_lwc,refrozenlay,totrunoff
    

def runoff(dz,rho,Mhead,Mtheta,Mthetar,Mthetar_old,MeffSat,Mlwc,Mtheta_sat,theta_min_fr,crtn_theta,slope,rhoimp,aquif,deltatime,totrunoff):
    '''
    This is the Greenland specific runoff function of Zuo and Oerlemans 1996 (21)
    We proceed to runoff only for layers of which water content is above theta_min_fr. CAUTION: this might be changed!!
    We don't apply runoff in the aquifer
    '''
    c1Z = 1.5*24*3600 # value in Zuo and Oerlemans 1996, converted in seconds [s]
    c2Z = 25*24*3600 # Zuo and Oerlemans 1996 [s]
    c3Z = 140 # Zuo and Oerlemans 1996 [/]
    tcarac = c1Z + c2Z*np.exp(-1*c3Z*slope) # Zuo and Oerlemans 1996 [s]
    wet_layers = np.where(Mtheta>theta_min_fr)[0] # other possibility: apply runoff to all layers where there is water
    #abice = np.where(rho>=rhoimp)[0] - 1
    #absat = np.where(MeffSat>=0.9)[0] - 1
    #abicesat = np.unique(np.append(abice,absat))
    runoff_layers = np.copy(wet_layers)
    #print('Runoff layers are:',runoff_layers)
    runoff = np.zeros_like(dz) # lwc that will be moved by lateral runoff [m]
    for index in runoff_layers:
        if (index < aquif): # and (rho[index]<830)):
            runoff[index] = deltatime*((Mtheta[index]*dz[index])-(Mthetar[index]*dz[index]))/tcarac # Zuo and Oerlemans 1996 (21), Lefebvre 2003 (1), Langen 2017 (13) [m]
            runoff[index] = min(runoff[index],((Mtheta[index]*dz[index])-(Mthetar[index]*dz[index]))) # Don't let runoff decrease Mtheta below Mthetar
            runoff[index] = min(runoff[index],(Mtheta[index]-crtn_theta/10)*dz[index]) # make sure to preserve numerical stability
            runoff[index] = max(runoff[index],0.) # make sure no negative runoff value
    
            Mtheta[index] -= runoff[index]/dz[index] # remove the runoff from the MFdom
            
            ## Update of all variables
            Mthetar[index] = np.minimum(0.02,0.9*Mtheta[index])
            #if Mtheta[index]<Mthetar[index]+1e-6:
                #if Mtheta[index]>crtn_theta/10:
                    #Mthetar[index] = Mtheta[index] - crtn_theta/10
                #if Mtheta[index]<=crtn_theta/10:
                    #Mthetar[index] = 0
            Mlwc[index] = Mtheta[index]*dz[index]
            MeffSat[index] = (Mtheta[index]-Mthetar[index])/(Mtheta_sat[index]-Mthetar[index])

    totrunoff += sum(runoff) # total amount of runoff
    return Mtheta,Mthetar,MeffSat,Mlwc,totrunoff
