# -*- coding: utf-8 -*-
"""
Created on Wed Apr 13 13:01:41 2022

@author: Eric.Honert

Code created to compute walking/running speed and extract metrics from IMUs

"""

# Import Libraries
import pandas as pd
import numpy as np
from numpy import cos,sin,arctan2
import scipy
import scipy.interpolate
from scipy.integrate import cumulative_trapezoid as cumtrapz
import scipy.signal as sig
import matplotlib.pyplot as plt
import os
import addcopyfighandler
from tkinter import messagebox

from IMUFunctions import (estIMU_FC_MS_walking, align_fuse_extract_IMU, findRotToLab, filtIMUsig,
                          intp_strides, computeRunSpeedIMU, selectStudyFoot,
                          askDataCheck, loadProcessingDecisions, saveProcessingDecision)


# Obtain IMU signals
fPath = 'Z:/Testing Segments/Outdoor/Hike_Trek/2026_Mechanistic_Hike_FullBootStability_Scarpa/IMU/'

save_on = 0

# Foot contact detection (walking). These were the defaults of the local
# detector this script used to carry; they are named here so a change is visible
# in the script rather than buried in IMUFunctions.
fc_jerk_thresh = 1e5    # squared jerk of ||acc|| needed to seed a candidate
fc_min_gap = 0.90       # s, shortest time between successive foot contacts
# deg, how far the foot may still rotate in the 0.4 s after a candidate and
# still count as a contact. This one is protocol-dependent and the evidence
# points both ways, so it is set here per study rather than taken from the
# library. On sustained trail descents (TrekInField, trekking boots) 90 beat
# 50 against the insoles. On a work-boot trail course (WorkwearInternalPanels,
# 27 trials, 9 subjects) 90 was worse by 7.5 pp recall and 11.7 pp precision,
# and worst on the trials 50 already handled well. 50 is the safer starting
# point; raise it only with insole evidence for the collection in hand, and
# never above about 120. See the docstring of estIMU_FC_MS_walking.
fc_gyro_int_thresh = 50

# 0 = no data check, nothing is asked or recorded
# 1 = ask only about trials with no recorded decision (the normal setting)
# 2 = re-review EVERY trial, including ones previously rejected. Use after
#     changing processing, when earlier decisions may no longer hold. This
#     mode is good for reruning files with a different threshold or examining
#     files after a different filter has been applied.
data_check = 1

# Data-quality decisions recorded by previous runs. Loading these is what
# stops a trial being judged twice. Reconciling first puts back any trial
# that was reinstated by hand in the decision file - it has to be done before
# the entries lists are built, or a restored file is not seen until next run.
# Named per script: one data folder is often read by several scripts, and
# they do not judge the same thing
scriptName = 'Walking_IMU'
decisions = loadProcessingDecisions(fPath, scriptName)

# High and Low G accelerometers: note that the gyro is in the low G file
# Hentries = [fName for fName in os.listdir(fPath) if fName.endswith('highg.csv') ] 
# Lentries = [fName for fName in os.listdir(fPath) if fName.endswith('lowg.csv')] 

Hentries = [fName for fName in os.listdir(fPath) if fName.endswith('highg.csv') and ('03391') in fName] 
# One IMU, one foot, for the whole study. Asked once and saved to
# StudyFoot.npy beside the data; delete that file to change the answer. This
# sets the sign of the inversion/eversion gyroscope below.
Foot = selectStudyFoot(fPath)

Lentries = [fName for fName in os.listdir(fPath) if fName.endswith('lowg.csv') and ('03391') in fName] 

# Functions
def plotStrides(inputAcc, inputGy, inputLandings, goodLandings, trialName = ''):
    """
    Function to plot interpolated strides for vertical acceleration and
    inversion/eversion gyroscope
    Function dependances: use intp_strides to generate interpolated strides

    Parameters
    ----------
    inputAcc : numpy array
        Input acceleration. Ex: Vertical acceleration (Nx1)
    inputGy : numpy array
        Input gyroscope signal. Ex: inversion/eversion velocity (Nx1) 
    inputLandings : numpy array
        Detected landings. From IMU: use estIMU_FC_MS_walking (Mx1)
    goodLandings : numpy array
        Filtered landings usually based on stride time (Qx1)
    trialName : str, optional
        Named on the figure, so the trial being judged is identified on
        screen. Needed now that the figure is reused between trials rather
        than a new one being opened each time.

    Returns
    -------
    fig : matplotlib figure
        Handle to the figure. The caller draws a second figure after this one
        and then saves this one, and savefig writes whichever figure is
        current, so the handle is needed to make it current again.

    """
    # plots interpolated stride, acc & gyro
    fig = plt.figure(101)
    # Cleared on entry. The figure number is reused every trial, and without
    # this each trial's strides were drawn on top of the last, so by the end
    # of a run the plot showed the whole study rather than the trial being
    # asked about.
    plt.clf()
    plt.subplot(1,2,1) # first plot
    plt.plot(intp_strides(inputAcc,inputLandings, goodLandings), 'k')
    plt.ylabel('Vertical Acceleration [m/s^2]')
    plt.subplot(1,2,2) # second plot
    plt.plot(intp_strides(inputGy,inputLandings, goodLandings), 'k')
    plt.ylabel('In/Ev Angular Velocity [deg/s]')
    fig.suptitle(trialName)
    plt.tight_layout()
    return fig

# Storing Variables
oSubject = []
oConfig = []
oSesh = []
oMovement = []

pGyr = []
pAcc = []
pJerk = []
rMLacc = []
rIEgyro = []
pEgyro = []
pIgyro = []
imuSpeed = []

# Filtering frequencies
acc_cut = 50
gyr_cut = 30

# Index through the low-g files
for ii in range(len(Lentries)):
    print(Lentries[ii])
    # Clear the previous trial's cyclic detections. They are assigned
    # inside conditionals, so a trial that skips a detection would keep
    # the last trial's events and be processed against them silently.
    iHS = []
    iMS = []
    iGS = []
    iHS_t = []
    appTO = []

    # A trial rejected in a previous run is skipped even if someone has moved
    # its files back into the main folder: the decision governs, not the folder
    priorDecision = decisions.get(Lentries[ii], '')
    if priorDecision == 'bad' and data_check != 2:
        print('Previously excluded, skipping: ' + Lentries[ii])
        continue
    # Load the trials here
    Ldf = pd.read_csv(fPath + Lentries[ii],sep=',', header = 0)
    Hdf = pd.read_csv(fPath + Hentries[ii],sep=',', header = 0)
    # Save trial information
    Subject = Lentries[ii].split(sep = "-")[0]
    Config = Lentries[ii].split(sep="-")[1] 
    Movement = Lentries[ii].split(sep="-")[2]
    Sesh = Lentries[ii].split(sep="-")[3][0]
    
    # Fuse the low-g & high-g accelerometers
    [IMUtime,iacc,igyr] = align_fuse_extract_IMU(Ldf,Hdf)
    # Convert the time
    IMUtime = (IMUtime - IMUtime[0])*(1e-6)        
    # Identify foot contact & midstance
    [iHS,iMS] = estIMU_FC_MS_walking(iacc,igyr,IMUtime,jerk_thresh=fc_jerk_thresh,
                                     min_gap=fc_min_gap,
                                     post_gyro_int_thresh=fc_gyro_int_thresh)
    
    # Examine where the start of the trial is by the 3 jumps
    # There should seem to be 2 "short" strides followed by a pause
    approx_CT = np.diff(iHS)
    iHS_t = IMUtime[iHS]
    
    # Counters
    jc = 0  # jump counter
    stc = 0 # start trial counter
    jj = 0
    up_thresh = 3e6 # This threshold should be modulated based on running or walking
        
    # Exclusion criteria for good strides: Based on step length: for bad detections
    iGS = np.where((np.diff(iHS_t) > .75)*(np.diff(iHS_t) < 2))[0]
    iHS = iHS[iGS]; iMS = iMS[iGS]
    iHS_t = IMUtime[iHS]
    
    # Further exclude strides to ensure that only consistent strides are used
    iGS = np.where((np.diff(iHS_t) > .75)*(np.diff(iHS_t) < 2))[0]
    
    # Debugging: Creation of dialog box for looking where foot contact are accurate
    answer = True # Defaulting to true: in case data_check is 0    
    if priorDecision == 'good' and data_check == 1:
        print('Previously accepted, not asking again: ' + Lentries[ii])
    elif data_check >= 1:
        # Both figures are drawn before the question is asked, so one answer
        # covers everything on screen. There were two dialogs here asking the
        # identical question, and the first answer was discarded except to
        # decide whether the stride plot was written out.
        strideFig = plotStrides(iacc[:,2], igyr[:,1], iHS, iGS, Lentries[ii])

        # Numbered and cleared, so each trial reuses this window rather than
        # opening a new one. A bare plt.figure() opened a fresh window every
        # trial and nothing ever closed them.
        plt.figure(102)
        plt.clf()
        plt.plot(IMUtime,iacc[:,2])
        plt.plot(iHS_t,iacc[iHS,2],'ro', label = 'Foot contact')
        plt.plot(iHS_t[iGS],iacc[iHS[iGS],2],'ko', label = 'Stride kept')
        plt.ylabel('Vertical Acceleration [m/s^2]')
        plt.xlabel('Time [sec]')
        plt.title(Lentries[ii])
        plt.legend(fontsize = 8)
        plt.tight_layout()

        # Drawn before the dialog opens, so the windows are not blank behind
        # the question
        plt.show(block = False)
        plt.pause(0.1)

        answer = askDataCheck()

        # The stride plot is kept for accepted trials. savefig writes whichever
        # figure is current, and figure 102 was drawn after it, so the stride
        # figure is made current again here before it is written.
        if answer == True:
            saveFolder = fPath + 'IMU_Plots'
            if os.path.exists(saveFolder) == False:
                os.mkdir(saveFolder)
            plt.figure(strideFig.number)
            plt.savefig(saveFolder + '/' + Lentries[ii].split(sep="_")[0]  +'.png')

        # Record the decision straight away, inside the loop, so a run that
        # fails later keeps every decision made so far. Nothing is moved:
        # the low-g and high-g files both stay put, and this record is what
        # keeps the trial out of the next run
        if answer is not None and (priorDecision == '' or data_check == 2):
            if answer == False:
                print('Adding file to bad file list')
                saveProcessingDecision(fPath, scriptName, Lentries[ii], 'bad',
                                       Subject=Subject, Config=Config,
                                       reason='rejected at the foot contact check')
            else:
                saveProcessingDecision(fPath, scriptName, Lentries[ii], 'good',
                                       Subject=Subject, Config=Config)

        plt.close('all')
        
          
    if answer == True:
        print('Estimating point estimates')
        # Compute IMU running speed
        imuSpeed = np.concatenate((imuSpeed,computeRunSpeedIMU(iacc,igyr,iHS,iMS,iGS,IMUtime)),axis = None)
        # Filter the IMU signals
        iacc = filtIMUsig(iacc,acc_cut,IMUtime)
        igyr = filtIMUsig(igyr,gyr_cut,IMUtime)
        # Inversion/eversion is signed about the fore-aft axis and the two feet
        # are mirror images, so one channel is negated to make the formulas
        # below mean the same thing on either foot. RIGHT is the reference here,
        # matching Performance_trailrun_extract_IMU_metrics.py, which reads
        # Rgyr[:,2] with no negation. The left foot is the one flipped.
        if Foot == 'Left':
            ie_gyro = -igyr[:,2]
        else:
            ie_gyro = igyr[:,2]

        # Compute stride metrics here
        jerk = np.linalg.norm(np.array([np.gradient(iacc[:,jj],IMUtime) for jj in range(3)]),axis=0)
        AccMag = np.linalg.norm(iacc,axis=1)
        for jj in iGS:
            pJerk.append(np.max(jerk[iHS[jj]:iHS[jj+1]]))
            pAcc.append(np.max(AccMag[iHS[jj]:iHS[jj+1]]))
            pGyr.append(np.abs(np.min(igyr[iHS[jj]:iHS[jj+1],1])))
            rMLacc.append(np.max(iacc[iHS[jj]:iHS[jj+1],1])-np.min(iacc[iHS[jj]:iHS[jj+1],1]))
            appTO = round(0.2*(iHS[jj+1]-iHS[jj])+iHS[jj])
            rIEgyro.append(np.max(ie_gyro[iHS[jj]:appTO])-np.min(ie_gyro[iHS[jj]:appTO]))
            pEgyro.append(abs(np.min(ie_gyro[iHS[jj]:appTO])))
            pIgyro.append(np.max(ie_gyro[iHS[jj]:appTO]))
            
        # Appending
        oSubject = oSubject + [Subject]*len(iGS)
        oConfig = oConfig + [Config]*len(iGS) 
        oMovement = oMovement + [Movement]*len(iGS)
        oSesh = oSesh + [Sesh]*len(iGS)
    
    # Clear variables
    iHS = []; iGS = []
    
outcomes = pd.DataFrame({'Subject':list(oSubject), 'Config': list(oConfig), 'Movement':list(oMovement),
                         'Order': list(oSesh), 'pJerk':list(pJerk),'pAcc':list(pAcc), 'pGyr':list(pGyr),
                           'rMLacc':list(rMLacc),'rIEgyro':list(rIEgyro),'pIgyro':list(pIgyro),'pEgyro':list(pEgyro),'imuSpeed':list(imuSpeed)})




if save_on == 1 and data_check < 2:
    # Note: written fresh each run, never appended. Appending duplicates every
    # row when a study is re-processed after more data has been collected.
    outcomes.to_csv(fPath+'0_Trail_CompIMUmetrics.csv',header=True,index=False)


