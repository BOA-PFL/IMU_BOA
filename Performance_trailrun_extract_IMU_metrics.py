# -*- coding: utf-8 -*-
"""
Created on Wed Apr 13 13:01:41 2022

@author: Eric.Honert

Notes:
    This code should only be run after extracting metrics from the GPS watch
    
    This code is only good for computing metrics from 1 IMU
    
    Updated footdetection 6/12/24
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

from IMUFunctions import (delimitTrialIMU, align_fuse_extract_IMU, findRotToLab,
                          filtIMUsig, intp_strides, computeRunSpeedIMU,
                          askDataCheck, loadProcessingDecisions, saveProcessingDecision)


# Overall File Path
oPath = 'Z:/Testing Segments/Outdoor/TrailRunning/2024/EH_Trail_Kailas_Perf_Jun24/'

# Obtain IMU signals
fPath = oPath + 'IMU/'

# Grab the GPS data for the timing of segments
GPStiming = pd.read_csv(oPath + 'GPS/CombinedGPS.csv')

save_on = 0

# 0 = no data check, nothing is asked or recorded
# 1 = ask only about trials with no recorded decision (the normal setting)
# 2 = re-review EVERY trial, including ones previously rejected. Use after
#     changing processing, when earlier decisions may no longer hold. This
#     mode is good for reruning files with a different threshold or examining
#     files after a different filter has been applied.
data_check = 1

# Data-quality decisions recorded by previous runs. Loading these is what
# stops a trial being judged twice. Named per script: one data folder is often
# read by several scripts, and they do not judge the same thing
scriptName = 'TrailRun_IMU'
decisions = loadProcessingDecisions(fPath, scriptName)

# The foot IMU for this collection. A serial is not a mounting location, it is
# whatever was strapped on that day, so check it per study rather than
# carrying this number across. In the 2025-2026 lab collections the foot is
# TS-03391 and TS-03399 is the pelvis; in-field trail running uses one IMU,
# on the foot
footSerial = '04116'

# Right High and Low G accelerometers: note that the gyro is in the low G file
RHentries = [fName for fName in os.listdir(fPath) if fName.endswith('highg.csv') and fName.count(footSerial)]
RLentries = [fName for fName in os.listdir(fPath) if fName.endswith('lowg.csv') and fName.count(footSerial)]

# Functions
def estIMU_HS_MS(acc,gyr,t,HS_thresh):
    """
    Function to estimate heel-strike and mid-stance indices from the IMU

    Parameters
    ----------
    acc : numpy array (Nx3)
        X,Y,Z acceleration from the IMU
    gyr : numpy array (Nx3)
        X,Y,Z gyroscope from the IMU
    t : numpy array (Nx1)
        time (seconds)
    HS_thresh : float/int
        threshold for detecting when heel strikes (foot contacts)

    Returns
    -------
    HS : list
        Heel-strike (foot contact events) indices
    MS : list
        Mid-stance indices

    """
    
    HS_sig = (np.gradient(np.linalg.norm(acc,axis=1),t))**2
    gyr_energy = (np.linalg.norm(gyr,axis=1))**2
    # Create a midstance detection signal
    MS_sig = gyr_energy
    # idx = np.linalg.norm(acc,axis = 1) > 2.5*9.81 # Only want values above 2g as they will be excluded, may need to reduce this threshold
    # MS_sig[idx] = 1e6
    
    # Set up a 2nd order 50 Hz low pass buttworth filter
    freq = 1/np.mean(np.diff(t))
    w = 50 / (freq / 2) # Normalize the frequency
    b, a = sig.butter(2, w, 'low')
    
    # Filter the IMU signals
    acc_filt = np.array([sig.filtfilt(b, a, acc[:,jj]) for jj in range(3)]).T

    window = 200
    jj = 400
    
    HS = []
    
    while jj < len(HS_sig)-1500:
        if HS_sig[jj] > HS_thresh:
            # Find the maximum
            jj = np.argmax(HS_sig[jj:jj+window])+jj         
            HS_idx = np.argmax(acc[jj-window:jj+window,2])+jj-window
            pre_vel = np.trapezoid(acc_filt[HS_idx-150:HS_idx ,2],t[HS_idx-150:HS_idx])
            if pre_vel < -0.5 and acc[HS_idx,2] > 2:
                HS.append(HS_idx)
                jj = jj+500
        jj = jj+1

    # Compute the mid-stance indicies: full "for" loop listed below for debugging
    MS = np.array([(np.argmin(MS_sig[HS[jj]:HS[jj]+int((HS[jj+1]-HS[jj])*0.5)])+HS[jj])  for jj in range(len(HS)-1)]) 
    # MS = []
    # for jj in range(len(HS)-1):
    #     print(jj)
    #     MS.append(np.argmin(MS_sig[HS[jj]+10:HS[jj]+int((HS[jj+1]-HS[jj])*0.2)])+HS[jj]+10)
    
    HS = np.array(HS[:-1])  
        
    
    return [HS,MS]


def findIMUtrial(trialKey, entries):
    """
    Find the one IMU file belonging to a GPS trial, or report why not.

    The match is anchored to the end of the trial name rather than being a
    bare substring test. A substring test cannot tell 'BOA-1' from 'BOA-10',
    and it cannot tell one trial from two recordings of the same trial. This
    one handles the first and reports the second instead of guessing, which
    is what the old loop did: it had no break, so the last file to match won.

    Parameters
    ----------
    trialKey : str
        Subject-Config-Session, assembled from the GPS table.
        Ex: 'ChrisRyan-BOA-4'
    entries : list of str
        Low-g IMU file names to search.
        Ex: 'KailasTrailTest-ChrisRyan-BOA-4_TS-04116_2024-06-17-13-50-18_lowg.csv'

    Returns
    -------
    idx : int
        Index into entries of the one matching file, or -1 when the trial
        cannot be identified, whether from no match or from several.
    hits : list
        Every index that matched. Returned so the caller can tell "no file"
        apart from "two files" and report the difference.

    """
    hits = []

    for jj, entry in enumerate(entries):
        # Everything before the serial is the trial name. Cutting here keeps
        # the timestamp and the serial number out of the comparison, so only
        # the name is being matched
        stem = entry.split('_TS-')[0]
        # Anchored at the end: 'ChadPrichard-BOA-1' does not match a stem
        # ending in 'ChadPrichard-BOA-10', which a substring test would
        exactName = (stem == trialKey)
        suffixName = stem.endswith('-' + trialKey)
        if exactName or suffixName:
            hits.append(jj)

    if len(hits) == 1:
        idx = hits[0]
    else:
        idx = -1

    return [idx, hits]


# Preallocate variables
oSubject = []
oConfig = []
oSesh = []
oLabel = np.array([])
oSide = []
oSpeed = np.array([])

pGyr = []
pJerk = []
rMLacc = []
rIEgyro = []
pEgyro = []
pIgyro = []
pAcc = []

# Filtering frequencies
acc_cut = 50
gyr_cut = 30

# Association audit. The GPS table is typed by hand and the IMU file names
# come from the sensor, so the two drift apart: a trial recorded twice, a
# config renamed in one place and not the other. Checking the whole thing
# before any processing means an association problem is seen at the start of
# the run, rather than guessed at from a short outcomes file afterwards.
print('')
print('GPS to IMU association')

claimedFiles = []
nClean = 0

for ii in range(0,len(GPStiming)):
    auditKey = GPStiming.Subject[ii] + '-' + GPStiming.Config[ii] + '-' + str(GPStiming.Sesh[ii])
    [auditIdx, auditHits] = findIMUtrial(auditKey, RLentries)
    claimedFiles = claimedFiles + auditHits

    if auditIdx >= 0:
        nClean = nClean + 1
    elif len(auditHits) == 0:
        print('   no IMU file  : ' + auditKey)
    else:
        print('   AMBIGUOUS    : ' + auditKey + ', ' + str(len(auditHits)) + ' files match')
        for auditJJ in auditHits:
            print('                  ' + RLentries[auditJJ])

for jj in range(0,len(RLentries)):
    if jj not in claimedFiles:
        print('   no GPS row   : ' + RLentries[jj])

print('   %d of %d GPS rows matched exactly one IMU trial' % (nClean, len(GPStiming)))
print('')

# Index through the GPS file as that has all entries possible
for ii in range(0,len(GPStiming)):
    # Find the correct files if there
    # Clear the previous trial's cyclic detections. They are assigned
    # inside conditionals, so a trial that skips a detection would keep
    # the last trial's events and be processed against them silently.
    RHS = []
    RMS = []
    RGS = []
    RHS_t = []

    GPSstr = GPStiming.Subject[ii] + '-' + GPStiming.Config[ii]  + '-' + str(GPStiming.Sesh[ii])

    # Check to make sure there is an IMU trial for the selected GPS trial.
    # This was a bare substring test in a loop with no break, so the LAST
    # file that happened to contain the key won and nothing reported it
    [Rtrial, Rhits] = findIMUtrial(GPSstr, RLentries)
    if Rtrial >= 0:
        GoodTrial = 1
    else:
        GoodTrial = 0

    # Conditional statement. The two ways of failing to identify a trial
    # need different answers from a person, so they are reported apart
    if GoodTrial == 0 and len(Rhits) == 0:
        print('No IMU trial found for ' + GPSstr)
    if GoodTrial == 0 and len(Rhits) > 1:
        # Two recordings carry the same trial name. Which is the real trial
        # is not something this script can know, so it says so and moves on
        # rather than picking one. Resolve it by moving or renaming the spare
        # file, or by writing an explicit exception here
        print('AMBIGUOUS, skipping ' + GPSstr + ': ' + str(len(Rhits)) + ' IMU files match')

    if GoodTrial == 1:
        print(RLentries[Rtrial])

        # A trial rejected in a previous run is skipped even if someone has
        # moved its files back into the main folder: the decision governs,
        # not the folder
        priorDecision = decisions.get(RLentries[Rtrial], '')
        if priorDecision == 'bad' and data_check != 2:
            print('Previously excluded, skipping: ' + RLentries[Rtrial])
            continue

        # The high-g partner is derived from the low-g name rather than
        # taken from RHentries at the same index. The two lists line up on
        # this collection, 41 and 41 with no disagreement, but only because
        # every trial happens to have both files. One missing partner would
        # slide the lists apart and fuse every later trial with the wrong
        # high-g file, which nothing would report
        RHname = RLentries[Rtrial].replace('_lowg.csv', '_highg.csv')
        if os.path.exists(fPath + RHname) == False:
            print('No high-g partner for ' + RLentries[Rtrial] + ', skipping')
            continue

        # Load the trials here
        RLdf = pd.read_csv(fPath + RLentries[Rtrial],sep=',', header = 0)
        RHdf = pd.read_csv(fPath + RHname,sep=',', header = 0)
        
        # Align & fuse the high and low-g accelerometer signals. Extract time
        # and gyro as well.
        [Rtime,Racc,Rgyr] = align_fuse_extract_IMU(RLdf,RHdf)
        #______________________________________________________________________
        # Trial Segmentation
        # Keyed by Rtrial, the IMU file actually loaded above. This was
        # RLentries[ii], but ii indexes the GPS table and Rtrial indexes the
        # IMU file list - different lists, and on the Kailas collection they
        # disagree on 29 of 39 trials. The hand-picked window was being saved
        # under another trial's name and loaded back for that trial on the
        # next run, cropping it to the wrong region without complaint
        segFile = fPath + RLentries[Rtrial] + 'TrialSeg.npy'
        if os.path.exists(segFile):
            # Load the trial segmentation
            trial_segment = np.load(segFile, allow_pickle =True)
        else:
            # Segment the trial based on the gyroscope deteciton signal
            trial_segment = delimitTrialIMU(Racc[:,2])
            # Save the trial segmentation
            np.save(segFile,trial_segment)
        #______________________________________________________________________
        # Use only the data from the pre-selected region
        TS = int(trial_segment[0]); TE = int(trial_segment[1])
        Rtime = Rtime[TS:TE]
        Racc = Racc[TS:TE,:]; Rgyr = Rgyr[TS:TE,:]
        #______________________________________________________________________        
        # Convert the time
        Rtime = (Rtime - Rtime[0])*(1e-6)
        
        # Identify foot contact & midstance
        [RHS,RMS] = estIMU_HS_MS(Racc,Rgyr,Rtime,5e7)
        # Generally, the first 3 detected HS are from hops (manually checked as well)
        R_start = Rtime[RHS[2]]
        RHS = RHS[3:]; RHS_t = Rtime[RHS]
        RMS = RMS[3:]
        
        # Find good strides
        RGS = np.where((np.diff(RHS) > 0.5)*(np.diff(RHS_t) < 1.5))[0]
        answer = True # Defaulting to true: in case data_check is 0
        if priorDecision == 'good' and data_check == 1:
            print('Previously accepted, not asking again: ' + RLentries[Rtrial])
        elif data_check >= 1:
            # Numbered and cleared, so each trial reuses these two windows
            # rather than opening new ones. A bare plt.plot drew onto whatever
            # figure happened to be current, which was figure 101 left over
            # from the previous trial, and nothing ever cleared it
            plt.figure(102)
            plt.clf()
            # Examine foot contact detections:
            plt.plot(Rtime,Racc[:,2])
            plt.plot(RHS_t,Racc[RHS,2],'ro')
            plt.plot(RHS_t[RGS],Racc[RHS[RGS],2],'ko')
            plt.ylabel('Vertical Acceleration [m/s^2]')
            plt.xlabel('Time [sec]')
            plt.title(RLentries[Rtrial])
            # Look at acceleration and gyro for each different section
            GS_up = []; GS_top = []; GS_dwn = []
            for jj in RGS:
                if RHS_t[jj] < float(GPStiming.EndS1[ii]+R_start):
                    GS_up.append(jj)
                elif RHS_t[jj] > float(GPStiming.StartS2[ii]+R_start) and RHS_t[jj] < float(GPStiming.EndS2[ii]+R_start):
                    GS_top.append(jj)
                elif RHS_t[jj] > float(GPStiming.StartS3[ii]+R_start):
                    GS_dwn.append(jj)
            
            strideFig = plt.figure(101)
            plt.clf()
            strideFig.suptitle(RLentries[Rtrial])
            plt.subplot(2,3,1)
            plt.plot(intp_strides(Racc[:,2],RHS, GS_up))
            plt.ylabel('Vertical Acceleration [m/s^2]')
            plt.title('Uphill')
            
            plt.subplot(2,3,2)
            plt.plot(intp_strides(Racc[:,2],RHS, GS_top))
            plt.title('Top')
            
            plt.subplot(2,3,3)
            plt.plot(intp_strides(Racc[:,2],RHS, GS_dwn))
            plt.title('Downhill')
            
            plt.subplot(2,3,4)
            plt.plot(intp_strides(Rgyr[:,1],RHS, GS_up))
            plt.ylabel('In/Ev Gyro [deg/s]')
            plt.xlabel('% Stride')
            
            plt.subplot(2,3,5)
            plt.plot(intp_strides(Rgyr[:,1],RHS, GS_top))
            plt.xlabel('% Stride')
            
            plt.subplot(2,3,6)
            plt.plot(intp_strides(Rgyr[:,1],RHS, GS_dwn))
            plt.xlabel('% Stride')
            plt.tight_layout()


            # Drawn before the dialog opens, so the windows are not blank
            # behind the question
            plt.show(block = False)
            plt.pause(0.1)

            answer = askDataCheck()

            # The stride plot is kept for accepted trials. This used to be
            # written BEFORE the question was asked, against the default
            # answer of True, so a trial the reviewer then rejected still left
            # its figure behind. savefig writes whichever figure is current,
            # so the stride figure is made current again here
            if answer == True:
                saveFolder = fPath + 'IMU_Plots'
                if os.path.exists(saveFolder) == False:
                    os.mkdir(saveFolder)
                plt.figure(strideFig.number)
                plt.savefig(saveFolder + '/' + RLentries[Rtrial].split(sep="_")[0]  +'.png')

            # Record the decision straight away, inside the loop, so a run
            # that fails later keeps every decision made so far. Nothing is
            # moved: the low-g and high-g files both stay put, and this record
            # is what keeps the trial out of the next run
            if answer is not None and (priorDecision == '' or data_check == 2):
                if answer == False:
                    print('Adding file to bad file list')
                    saveProcessingDecision(fPath, scriptName, RLentries[Rtrial], 'bad',
                                           Subject=GPStiming.Subject[ii],
                                           Config=GPStiming.Config[ii],
                                           reason='rejected at the foot contact check')
                else:
                    saveProcessingDecision(fPath, scriptName, RLentries[Rtrial], 'good',
                                           Subject=GPStiming.Subject[ii],
                                           Config=GPStiming.Config[ii])

            plt.close('all')

        if answer == True:
            print('Computing point estimates')
            # Compute the step-by-step running speed
            # computeRunSpeedIMU returns exactly one speed per element of
            # RGS. RGS was then truncated by two and oSpeed was not, so the
            # speed column grew two faster than every other column each trial
            # and the final DataFrame could not be built at all. Both are
            # truncated together here, which keeps whichever strides the
            # original -2 was meant to drop. That intent is undocumented, so
            # if the last two strides are in fact fine, drop both lines
            Rspeed = computeRunSpeedIMU(Racc,Rgyr,RHS,RMS,RGS,Rtime)
            RGS = RGS[0:-2]
            Rspeed = Rspeed[0:len(RGS)]

            # Filter the IMU signals
            Racc = filtIMUsig(Racc,acc_cut,Rtime)
            Rgyr = filtIMUsig(Rgyr,gyr_cut,Rtime)
            # Compute stride metrics here
            Rjerk = np.linalg.norm(np.array([np.gradient(Racc[:,jj],Rtime) for jj in range(3)]),axis=0)
            Racc_mag = np.linalg.norm(Racc,axis=1)
            for jj in RGS:
                pJerk.append(np.max(Rjerk[RHS[jj]:RHS[jj+1]]))
                pAcc.append(np.max(Racc_mag[RHS[jj]:RHS[jj+1]]))
                pGyr.append(np.abs(np.min(Rgyr[RHS[jj]:RHS[jj+1],1])))
                rMLacc.append(np.max(Racc[RHS[jj]:RHS[jj+1],1])-np.min(Racc[RHS[jj]:RHS[jj+1],1]))
                appTO = round(0.2*(RHS[jj+1]-RHS[jj])+RHS[jj])
                rIEgyro.append(np.max(Rgyr[RHS[jj]:appTO,2])-np.min(Rgyr[RHS[jj]:appTO,2]))
                pEgyro.append(np.abs(np.min(Rgyr[RHS[jj]:appTO,2])))
                pIgyro.append(np.max(Rgyr[RHS[jj]:appTO,2]))
            
            # Create labels for saving data
            Rlabel = np.array([0]*len(RGS))
            # Uphill label
            idx = RHS_t[RGS] < float(GPStiming.EndS1[ii]+R_start)
            Rlabel[idx] = 1
            # Top label
            idx = (RHS_t[RGS] > float(GPStiming.StartS2[ii]+R_start))*(RHS_t[RGS] < float(GPStiming.EndS2[ii]+R_start))
            Rlabel[idx] = 2
            # Bottom label
            idx = RHS_t[RGS] > float(GPStiming.StartS3[ii]+R_start)
            Rlabel[idx] = 3
            
            # Appending
            oSubject = oSubject + [GPStiming.Subject[ii]]*len(RGS)
            oConfig = oConfig + [GPStiming.Config[ii]]*len(RGS)
            oSesh = oSesh + [GPStiming.Sesh[ii]]*len(RGS)
            oLabel = np.concatenate((oLabel,Rlabel),axis = None)
            oSide = oSide + ['R']*len(RGS)
            oSpeed = np.concatenate((oSpeed,Rspeed),axis = None)
        else:
            # This used to say 'No IMU Trial found', which is the one thing it
            # cannot mean: a trial only reaches here once its IMU file has
            # been loaded. It is the reviewer rejecting the trial. The real
            # no-trial case is reported where GoodTrial is tested
            print('Trial rejected at the data check: ' + RLentries[Rtrial])


outcomes = pd.DataFrame({'Subject':list(oSubject), 'Side':list(oSide), 'Config': list(oConfig),'Sesh': list(oSesh),
                          'Label':list(oLabel), 'pJerk':list(pJerk), 'pAcc':list(pAcc), 'pGyr':list(pGyr),'rMLacc':list(rMLacc),'rIEgyro':list(rIEgyro),'pEgyro':list(pEgyro),'pIgyro':list(pIgyro),'imuSpeed':list(oSpeed)})

if save_on == 1 and data_check < 2:
    # Note: written fresh each run, never appended. Appending duplicates every
    # row when a study is re-processed after more data has been collected.
    outcomes.to_csv(fPath+'0_IMUmetrics.csv',header=True)


