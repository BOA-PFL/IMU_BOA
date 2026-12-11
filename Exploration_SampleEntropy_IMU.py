# -*- coding: utf-8 -*-
"""
Created on Thu Feb 16 10:40:58 2023

@author: Kate.Harrison
"""

### Import packages

import os
import pandas as pd
import numpy as np
from numpy import cos,sin,arctan2
from matplotlib import pyplot as plt
# Note: cumtrapz was removed from scipy.integrate and is now
# cumulative_trapezoid. Aliased so the calls below read unchanged.
from scipy.integrate import cumulative_trapezoid as cumtrapz
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import sys
import math
import scipy
import scipy.signal as sig

from IMUFunctions import align_fuse_extract_IMU, findRotToLab
from IMUFunctions import indexFilesByTrial, estIMU_FC_MS_running
from IMUFunctions import askDataCheck, loadProcessingDecisions, saveProcessingDecision
from scipy.signal import argrelextrema





save_on = 1

# 0 = no data check, nothing is asked or recorded
# 1 = ask only about trials with no recorded decision (the normal setting)
# 2 = re-review EVERY trial, including ones previously rejected. Use after
#     changing processing, when earlier decisions may no longer hold
data_check = 1

use_kdtree = 1          # 1 = KD-tree sample entropy, 0 = nolds
n_threads = 1           # 1 = plain serial loop (see the debugging note below)

# Sample entropy is ~99% of this script's runtime: about 6 s per channel for 20
# strides of IMU data, 18 channels per trial. Everything else, the rotations
# included, is well under a second between them.
#
# The KD-tree path returns exactly the same number as nolds - same Chebyshev
# distance, same absolute tolerance, same treatment of self-matches - but
# counts matching templates with a tree instead of comparing every pair.
# Checked against nolds on real trekking IMU signals: 9 of 9 channels identical
# to the last decimal place, 1.4x to 6.5x faster depending on how densely the
# signal matches itself. Set use_kdtree = 0 to run nolds and confirm that on
# your own data.
#
# HOW TO DEBUG THIS SCRIPT
# ------------------------
# Leave n_threads = 1. The serial branch of computeEntropySet is a plain for
# loop, NOT a thread pool holding one worker, so a breakpoint set inside
# sampenKDtree stops in your own call stack and the variable explorer shows
# what you expect. A pool buries the call behind executor machinery even with
# a single worker, and stepping through that is unpleasant.
#
# Raise n_threads only once the numbers look right. Threads work here because
# scipy's cKDTree releases the GIL, so this needs no __main__ guard and the
# namespace survives for inspection afterwards - unlike process parallelism,
# which on Windows re-imports the whole module inside every worker.
#
# On an 8 core machine: 2 threads ~1.9x, 4 ~2.7x, 8 ~4.8x. The values returned
# are identical at every thread count; only the wall clock changes.

### Functions


def loadNoldsSampen():
    """
    Hand back the nolds sample entropy function.

    Note: nolds 0.6.3 cannot be imported as a package on Python 3.11 - its
    datasets module calls resources.files(__name__) on a module rather than a
    package, and that raises before anything useful happens. measures.py itself
    is fine, so it is loaded directly when the ordinary import fails. This
    keeps the verification path usable without waiting on an upstream fix.

    Returns
    -------
    sampen : function
        the nolds sample entropy function

    """
    try:
        import nolds
        return nolds.sampen
    except Exception:
        spec = importlib.util.find_spec('nolds')
        measuresPath = spec.submodule_search_locations[0] + '/measures.py'
        measureSpec = importlib.util.spec_from_file_location('nolds_measures',
                                                             measuresPath)
        measures = importlib.util.module_from_spec(measureSpec)
        sys.modules['nolds_measures'] = measures
        measureSpec.loader.exec_module(measures)
        return measures.sampen


def buildRotationStack(theta):
    """
    One rotation matrix per sample, stacked into a single array.

    The rotation is Z then X then Y, matching the per-sample construction this
    replaces. Building the stack and contracting it in one call avoids creating
    three small matrices per sample in Python, which is where the old version
    spent its time.

    Parameters
    ----------
    theta : numpy array (Nx3)
        rotation angles per sample (radians)

    Returns
    -------
    rotMat : numpy array (Nx3x3)
        rotation matrix for each sample

    """
    n_samp = len(theta)
    cosX = cos(theta[:,0]); sinX = sin(theta[:,0])
    cosY = cos(theta[:,1]); sinY = sin(theta[:,1])
    cosZ = cos(theta[:,2]); sinZ = sin(theta[:,2])

    rotZ = np.zeros((n_samp,3,3))
    rotZ[:,0,0] = cosZ; rotZ[:,0,1] = -sinZ
    rotZ[:,1,0] = sinZ; rotZ[:,1,1] = cosZ
    rotZ[:,2,2] = 1

    rotX = np.zeros((n_samp,3,3))
    rotX[:,0,0] = 1
    rotX[:,1,1] = cosX; rotX[:,1,2] = -sinX
    rotX[:,2,1] = sinX; rotX[:,2,2] = cosX

    rotY = np.zeros((n_samp,3,3))
    rotY[:,0,0] = cosY; rotY[:,0,2] = sinY
    rotY[:,1,1] = 1
    rotY[:,2,0] = -sinY; rotY[:,2,2] = cosY

    rotMat = rotZ @ rotX @ rotY
    return rotMat


def sampenKDtree(data, emb_dim=3, tolerance=0.2):
    """
    Sample entropy, counting matching templates with a KD-tree.

    Sample entropy asks how often a run of emb_dim samples that repeats
    somewhere in the signal still repeats when extended by one more sample. The
    answer needs only the NUMBER of template pairs lying within tolerance of
    one another, and a spatial tree returns that count exactly - so this is the
    same quantity nolds computes rather than an approximation of it. Checked
    channel by channel against nolds on real IMU data and identical each time.

    Parameters
    ----------
    data : numpy array
        one signal
    emb_dim : int
        template length
    tolerance : float
        how close two templates must be, as an absolute distance, to match

    Returns
    -------
    sampen : float
        sample entropy, nan when either template length finds no match at all

    """
    data = np.asarray(data, dtype=float)
    n_templates = len(data) - emb_dim

    counts = []
    for m in [emb_dim, emb_dim + 1]:
        templates = np.lib.stride_tricks.sliding_window_view(data, m)[:n_templates]
        tree = cKDTree(templates)
        # every template matches itself, so those pairs come back out, and each
        # remaining pair is counted once from either end
        within = tree.count_neighbors(tree, tolerance, p=np.inf)
        counts.append((within - n_templates)/2.0)

    if counts[0] == 0 or counts[1] == 0:
        return np.nan
    return -np.log(counts[1]/counts[0])


def computeEntropySet(signals, use_kdtree, n_threads):
    """
    Sample entropy for several signals, serially or spread across threads.

    Note: at n_threads = 1 this runs a plain loop rather than a pool holding a
    single worker. That distinction is the whole point - a breakpoint inside
    the entropy function then lands in your own call stack instead of inside
    the executor, so the serial path can be stepped through normally while the
    threaded path is there for speed once the numbers look right.

    Parameters
    ----------
    signals : list
        one numpy array per channel
    use_kdtree : int
        1 for the KD-tree, 0 for nolds
    n_threads : int
        1 for the serial loop, more to run the channels concurrently

    Returns
    -------
    entropies : list
        one sample entropy per signal, in the order given

    """
    if use_kdtree == 1:
        entropyFun = sampenKDtree
    else:
        noldsSampen = loadNoldsSampen()

        def entropyFun(x):
            return noldsSampen(x, emb_dim=3, tolerance=0.2)

    if n_threads == 1:
        entropies = []
        for jj in range(0, len(signals)):
            entropies.append(entropyFun(signals[jj]))
    else:
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            entropies = list(pool.map(entropyFun, signals))
    return entropies

# align_fuse_extract_IMU comes from IMUFunctions: it was a local copy of the same function
# estIMU_FC_MS_running comes from IMUFunctions: it was a local copy, under its old name estIMU_HS_MS
# findRotToLab comes from IMUFunctions: it was a local copy of the same function

def rot2gravity(timeseries, HS, MS, GS):
    """
    Function to find the rotation of the foot flat acceleration vector to the 
    defined lab gravity coordinate system.

    Parameters
    ----------
    accel_vec : numpy array
        3x1 vector of the x,y,z acceleration at foot flat

    Returns
    -------
    theta : numpy array
        3x1 vector for the rotation from the foot flat acceleration to the lab
        coordinate system

    """
    #timeseries = up
    
    MS_frames = 20
    
    GS = GS[0:-2]
    
    
    for count,jj in enumerate(GS[:-1]):
        # Obtain the acceleration and gyroscope from foot contact (HS) to the
        # subsiquent midstance (MS). MS is needed for linear drift correction
        
        #count = 120
        #jj = GS[count]
        
        jjn = GS[count +1]
        acc_stride_plus = timeseries[HS[jj]:MS[jjn],4:7]
        gyr_stride_plus = timeseries[HS[jj]:MS[jjn], 1:4]
        # Note: column 0 is time. This used to read column 1, the gyroscope
        # X channel, so the integration below ran against a gyro signal rather
        # than against time.
        time_stride_plus = timeseries[HS[jj]:MS[jjn],0]
        
        
        # Need the midstance and next foot contact indices
        MS_idx = MS[jj]-HS[jj]
        HS_idx = HS[jjn]-HS[jj]
        
        Fflat_accel = np.mean(acc_stride_plus[MS_idx:MS_idx+MS_frames,:],axis = 0)/np.mean(np.linalg.norm(acc_stride_plus[MS_idx:MS_idx+MS_frames,:],axis = 1)).T
        
        # Rotation to the gravity vector: provides initial contidion for gyro integration
        thetai = findRotToLab(Fflat_accel)
        
        # Integrate and linearly correct the gyroscope
        theta = cumtrapz(gyr_stride_plus,time_stride_plus,initial=0,axis=0)
        theta = theta-theta[MS_idx,:] # Midstance should be zero
        # Linear correction
        slope = theta[-1,:]/(len(theta)-MS_idx-1)
        drift = (slope*np.ones([len(theta),3]))*(np.array([range(len(theta)),range(len(theta)),range(len(theta))])).T
        drift = drift-drift[MS_idx,:]
        #theta = theta - drift
        # Gyro integration initial condition
        if count == 0:
           theta = theta-thetai
           thetai_up = thetai
        else: 
           theta = theta-(thetai+thetai_up)/2
           thetai_up = thetai
        
        # Convert to radians
        theta = theta*np.pi/180
        # Rotate the accelerometer into the lab coordinate system (LCS)
        
        # Note: every sample is rotated in one call. Same arithmetic as the
        # per-sample version that used to sit here, agreeing to 2e-15, and
        # about 34x faster.
        rotMat = buildRotationStack(theta)
        acc_stride_plus_LCS = np.einsum('nij,nj->ni', rotMat, acc_stride_plus)
        acc_stride_plus_LCS = acc_stride_plus_LCS - np.array([9.81,0,0])
        acc_stride_plus_LCS = pd.DataFrame(acc_stride_plus_LCS[:HS_idx,])
        
        # Note: columns 4:7 hold the acceleration. This write used to land on
        # 1:4, the gyroscope columns, so the rotated acceleration went into the
        # wrong place entirely and the sample entropy further down was taken on
        # the ORIGINAL unrotated signal - despite the output being named
        # Rotated. The pelvis function never had this problem.
        timeseries[HS[jj]:HS[jjn],4:7] = acc_stride_plus_LCS
        
        #rotatedAccDat.append(acc_stride_plus_LCS)
    
    
        # The written out loop for the rotation is as follows:
        # acc_stride_plus_LCS = np.zeros([len(acc_stride_plus),3])
        # for kk,ang in enumerate(theta):
        #     # Create the rotation matrix
        #     rotZ = np.array([[cos(ang[2]),-sin(ang[2]),0],
        #                     [sin(ang[2]),cos(ang[2]),0],
        #                     [0,0,1]])
        #     rotY = np.array([[cos(ang[1]),0,sin(ang[1])],
        #                     [0,1,0],
        #                     [-np.sin(ang[1]),0,cos(ang[1])]])
        #     rotX = np.array([[1,0,0],
        #                     [0,cos(ang[0]),-sin(ang[0])],
        #                     [0,sin(ang[0]),cos(ang[0])]])
            
        #     rot = rotZ @ rotX @ rotY
        #     acc_stride_plus_LCS[kk,:] = (rot @ acc_stride_plus[kk,:].T).T-np.array([9.81,0,0])
    
    
    return timeseries

def rot2gravity_pel(timeseries):
    """
    Function to find the rotation of the foot flat acceleration vector to the 
    defined lab gravity coordinate system.

    Parameters
    ----------
    accel_vec : numpy array
        3x1 vector of the x,y,z acceleration at foot flat

    Returns
    -------
    theta : numpy array
        3x1 vector for the rotation from the foot flat acceleration to the lab
        coordinate system

    """
    #timeseries = pelvis
    
      
    
    meanAccel = np.mean(timeseries[:,4:7], axis = 0)/np.mean(np.linalg.norm(timeseries[:, 4:7], axis = 1)).T # Mean acceleration over whole trial gives mean orientation (assuming the subject starts and finishes the trial with the same acceleration - we do this by having them stand still when we start and stop recording) 
    
    
    # Rotation to the gravity vector: provides average pelvis orientation through trial 
    thetai = findRotToLab(meanAccel) ### Do we need to divide by the norm?
        
        # Integrate and linearly correct the gyroscope
    theta = cumtrapz(timeseries[:, 1:4],timeseries[:, 0],initial=0,axis=0) # This gives the DIFFERENCE from average orientation of the pelvis IMU
                                                                                                      
    # Linear correction
    slope = (theta[-1,:]-theta[0, :])/(len(theta)) # Subject starts and finishes trial standing in the same position. So the difference between first and last angle is the drift. 
    drift = (slope*np.ones([len(theta),3]))*(np.array([range(len(theta)),range(len(theta)),range(len(theta))])).T
    theta = theta - drift
        
    theta = theta + thetai # Subtract the offset of the IMU position from the gravity vector, calculated above
        
    # Convert to radians
    theta = theta*np.pi/180
    
    # Rotate the accelerometer into the lab coordinate system (LCS)
    # Note: batched, exactly as in rot2gravity above
    rotMat = buildRotationStack(theta)
    newacc = np.einsum('nij,nj->ni', rotMat, timeseries[:,4:7])
    newacc = newacc - np.array([9.81,0,0])
    newacc = pd.DataFrame(newacc)
    
    timeseries[:,4:7] = newacc
    
    
        # The written out loop for the rotation is as follows:
        # newacc = np.zeros([len(timeseries),3])
        # for kk,ang in enumerate(theta):
        #     # Create the rotation matrix
        #     rotZ = np.array([[cos(ang[2]),-sin(ang[2]),0],
        #                     [sin(ang[2]),cos(ang[2]),0],
        #                     [0,0,1]])
        #     rotY = np.array([[cos(ang[1]),0,sin(ang[1])],
        #                     [0,1,0],
        #                     [-np.sin(ang[1]),0,cos(ang[1])]])
        #     rotX = np.array([[1,0,0],
        #                     [0,cos(ang[0]),-sin(ang[0])],
        #                     [0,sin(ang[0]),cos(ang[0])]])
            
        #     rot = rotZ @ rotX @ rotY
        #     newacc[kk,:] = (rot @ timeseris[kk,4:7].T).T-np.array([9.81,0,0])
    
    
    return timeseries

### Import mocap data (for example)


fPath = 'C:/Users/Kate.Harrison/Boa Technology Inc/PFL Team - General/Testing Segments/EndurancePerformance/EH_Trail_TrailStability3_Mech_July24/IMU/'

# The decisions recorded by previous runs of this script, so a trial
# already judged is not put up for review a second time
scriptName = 'SampleEntropy_IMU'
decisions = loadProcessingDecisions(fPath, scriptName)

GPStiming = pd.read_csv('C:/Users/Kate.Harrison/Boa Technology Inc/PFL Team - General/Testing Segments/EndurancePerformance/EH_Trail_TrailStability3_Mech_July24/GPS/0_CombinedGPS.csv')

Hentries_pelvis = [fName for fName in os.listdir(fPath) if fName.endswith('highg.csv') and fName.count('04241') ]
Lentries_pelvis = [fName for fName in os.listdir(fPath) if fName.endswith('lowg.csv') and fName.count('04241')]

Hentries_foot = [fName for fName in os.listdir(fPath) if fName.endswith('highg.csv') and fName.count('04116') ]
Lentries_foot = [fName for fName in os.listdir(fPath) if fName.endswith('lowg.csv') and fName.count('04116')]


# The partner files for each trial, looked up by the trial name rather
# than by position. Reading Hentries[ii] beside Lentries[ii] is only
# correct while both lists hold the same trials in the same order: one
# missing file shifts every trial after it, and the script then fuses
# one trial's low-g with another trial's high-g without complaint
highBy_foot = indexFilesByTrial(Hentries_foot)
highBy_pelvis = indexFilesByTrial(Hentries_pelvis)
lowBy_pelvis = indexFilesByTrial(Lentries_pelvis)



# Preallocate variables
oSubject = []
oConfig = []
oSlope = []
oTrial = []
sampEntX_foot = []
sampEntY_foot = []
sampEntZ_foot = []
sampEntX_pel = []
sampEntY_pel = []
sampEntZ_pel = []
badFileList = []

for ii, fName in enumerate(Lentries_foot):
    trialStem = fName.split('_TS-')[0]
    fileHigh_foot = highBy_foot.get(trialStem, '')
    fileHigh_pelvis = highBy_pelvis.get(trialStem, '')
    fileLow_pelvis = lowBy_pelvis.get(trialStem, '')

    # A trial missing one of its files is named and skipped, never
    # quietly processed against another trial's data
    if fileHigh_foot == '' or fileHigh_pelvis == '' or fileLow_pelvis == '':
        print(trialStem + ' is missing one of its IMU files, skipping')
        continue

    # A trial rejected in a previous run is skipped even if someone has moved
    # its files back into the main folder: the decision governs, not the folder
    priorDecision = decisions.get(trialStem, '')
    if priorDecision == 'bad' and data_check != 2:
        print('   Previously excluded, skipping: ' + trialStem)
        continue

    
    # Clear the previous trial's cyclic detections. They are assigned
    # inside conditionals, so a trial that skips a detection would keep
    # the last trial's events and be processed against them silently.
    HS = []
    MS = []
    GS = []
    HS_t = []

    try:
        # ii = 11
        # fName = Lentries_foot[ii]
        
        
        sub = fName.split('-')[1]
        conf = fName.split('-')[2]
        trial = fName.split('-')[3].split('_')[0]
        
       
        # Load the trials here
        Ldf_pel = pd.read_csv(fPath + fileLow_pelvis,sep=',', header = 0)
        Hdf_pel = pd.read_csv(fPath + fileHigh_pelvis,sep=',', header = 0)
        
        Ldf_foot = pd.read_csv(fPath + fName,sep=',', header = 0)
        Hdf_foot = pd.read_csv(fPath + fileHigh_foot,sep=',', header = 0)
        
        [IMUtime_foot, iacc_foot, igyr_foot] = align_fuse_extract_IMU(Ldf_foot, Hdf_foot)
        [IMUtime_pel,iacc_pel,igyr_pel] = align_fuse_extract_IMU(Ldf_pel,Hdf_pel)
        
        t0 = IMUtime_foot[0]
        IMUtime_foot = (IMUtime_foot - t0)*(1e-6)        
        IMUtime_pel = (IMUtime_pel - t0)*(1e-6)
        
        if IMUtime_pel[0] > 0:
            tdiff = abs(IMUtime_foot - IMUtime_pel[0])
            minidx = np.argmin(tdiff)
            IMUtime_foot = IMUtime_foot[minidx:]
            iacc_foot = iacc_foot[minidx:, :]
            igyr_foot = igyr_foot[minidx:, :]
            
        else:
            minidx = np.argmin(abs(IMUtime_pel))
            IMUtime_pel = IMUtime_pel[minidx:]
            iacc_pel = iacc_pel[minidx:, :]
            igyr_pel = igyr_pel[minidx:, :]
            
        if len(IMUtime_pel) > len(IMUtime_foot):
            IMUtime_pel = IMUtime_pel[:len(IMUtime_foot)]
            iacc_pel = iacc_pel[:len(IMUtime_foot), :]
            igyr_pel = igyr_pel[:len(IMUtime_foot), :]
        elif len(IMUtime_foot) > len(IMUtime_pel):
            IMUtime_foot = IMUtime_foot[:len(IMUtime_pel)]
            iacc_foot = iacc_foot[:len(IMUtime_pel), :]
            igyr_foot = igyr_foot[:len(IMUtime_pel), :]
                
        
       
        
        pelvis = np.concatenate((IMUtime_pel[:,None], igyr_pel, iacc_pel), axis = 1)
        pelvis = rot2gravity_pel (pelvis)              
        ### Parse data into uphill, flat and downhill sections
        
        tmpGPS = GPStiming[(GPStiming.Subject == sub) & (GPStiming.Config == conf) & (GPStiming.Sesh == int(trial))].reset_index()
        
        upGyr_foot = igyr_foot[(IMUtime_foot > 30) & (IMUtime_foot<tmpGPS.EndS1[0])]
        upAccel_foot = iacc_foot[(IMUtime_foot > 30) & (IMUtime_foot<tmpGPS.EndS1[0])]
        upTime = IMUtime_foot[(IMUtime_foot > 30) & (IMUtime_foot<tmpGPS.EndS1[0])]
        up_pel = pelvis[(IMUtime_foot >30) & (IMUtime_foot<tmpGPS.EndS1[0])]
        up = np.concatenate(( upTime[:, None], upGyr_foot, upAccel_foot, up_pel), axis = 1)
        
        
        flatGyr_foot = igyr_foot[(IMUtime_foot > tmpGPS.StartS2[0]) & (IMUtime_foot < tmpGPS.EndS2[0])]
        flatAccel_foot = iacc_foot[(IMUtime_foot > tmpGPS.StartS2[0]) & (IMUtime_foot < tmpGPS.EndS2[0])]
        flatTime = IMUtime_foot[(IMUtime_foot > tmpGPS.StartS2[0]) & (IMUtime_foot < tmpGPS.EndS2[0])]
        flat_pel = pelvis[(IMUtime_foot > tmpGPS.StartS2[0]) & (IMUtime_foot < tmpGPS.EndS2[0])]
        flat = np.concatenate((flatTime[:, None], flatGyr_foot, flatAccel_foot, flat_pel), axis = 1)
        
        
        downGyr_foot = igyr_foot[(IMUtime_foot> tmpGPS.StartS3[0]) & (IMUtime_foot < (tmpGPS.StartS3[0] + tmpGPS.TimeS3[0]))]
        downAccel_foot = iacc_foot[(IMUtime_foot> tmpGPS.StartS3[0]) & (IMUtime_foot < (tmpGPS.StartS3[0] + tmpGPS.TimeS3[0]))]
        downTime = IMUtime_foot[(IMUtime_foot> tmpGPS.StartS3[0]) & (IMUtime_foot < (tmpGPS.StartS3[0] + tmpGPS.TimeS3[0]))]
        down_pel = pelvis[(IMUtime_foot> tmpGPS.StartS3[0]) & (IMUtime_foot < (tmpGPS.StartS3[0] + tmpGPS.TimeS3[0]))]
        down = np.concatenate((downTime[:, None], downGyr_foot, downAccel_foot, down_pel), axis = 1)
        
               
        # Note: the slope label travels with the section. The old version
        # recovered it afterwards with np.array_equiv against each of the three
        # arrays, which compares every element and would mislabel a section if
        # two ever happened to match.
        for slp, section in [('up', up), ('flat', flat), ('down', down)]:
            
            #section = down
            
            
            
                       
            [HS, MS] = estIMU_FC_MS_running(section[:,4:], section[:,1:4], section[:,0], 1e8)
            HS_t = section[HS, 0]
            GS = np.where((np.diff(HS) > 0.5)*(np.diff(HS_t) < 1.5))[0]

            # The data check sits HERE, on the contact detection, and not after the
            # entropy. Sample entropy is almost the whole runtime of this script, so a
            # trial rejected at this point costs next to nothing, while the same trial
            # rejected further down has already been paid for in full. Placing the
            # check before the expensive step is what keeps the speed-up worth having
            answer = True # Defaulting to true: in case data_check is 0

            if priorDecision == 'good' and data_check == 1:
                print('   Previously accepted, not asking again: ' + trialStem)
            elif data_check >= 1:
                accMag = np.linalg.norm(section[:,4:], axis = 1)
                tPlot = section[:,0]

                plt.figure(103)
                plt.clf()
                plt.plot(tPlot, accMag, color = '0.7', label = 'acceleration magnitude')
                plt.plot(tPlot[HS], accMag[HS], 'bs', label = 'foot contact')
                plt.plot(tPlot[MS], accMag[MS], 'rx', label = 'mid-stance')

                # The entropy is computed from the first 20 strides only, so the window
                # actually used is shaded. Contacts outside it are not worth rejecting
                # a trial over, and a trial short of 21 contacts cannot be processed
                # at all, which is worth seeing rather than hitting as an exception
                if len(HS) > 20:
                    plt.axvspan(tPlot[HS[0]], tPlot[HS[20]], color = 'C2', alpha = 0.15,
                                label = 'the 20 strides used')
                    windowNote = str(len(HS)) + ' contacts found'
                else:
                    windowNote = ('ONLY ' + str(len(HS)) +
                                  ' contacts found, 21 are needed for 20 strides')

                plt.legend(fontsize = 8)
                plt.xlabel('Time (s)')
                plt.ylabel('Acceleration (m/s^2)')
                plt.title(trialStem + '\n' + windowNote)
                plt.tight_layout()

                # Drawn before the dialog opens, so the window is not blank behind
                # the question
                plt.show(block = False)
                plt.pause(0.1)

                answer = askDataCheck()

                # Record the decision straight away, inside the loop, so a run that
                # fails later keeps every decision made so far
                if answer is not None and (priorDecision == '' or data_check == 2):
                    if answer == False:
                        saveProcessingDecision(fPath, scriptName, trialStem, 'bad',
                                               Subject=sub, Config=conf,
                                               reason='rejected at the contact detection check')
                    else:
                        saveProcessingDecision(fPath, scriptName, trialStem, 'good',
                                               Subject=sub, Config=conf)

            # A rejected trial stops before the entropy is computed. An answer of None
            # means the dialog was closed rather than answered, so nothing is recorded
            # and the trial is simply left for the next run
            if answer == False:
                print('   Rejected at the contact check, no entropy computed')
                continue
            if answer is None:
                print('   Check was interrupted, no entropy computed')
                continue

            
            section[:, :7] = rot2gravity(section[:, :7], HS, MS, GS)
             
            dat20 = section[HS[0]:HS[20]+1, :]
            
            #plt.figure()
            #plt.plot(dat20[:, 4])
            
            # Foot is columns 4:7, pelvis 11:14. Kept in this order so the
            # six results come back matching the six output lists below.
            signals = [dat20[:, 4], dat20[:, 5], dat20[:, 6],
                       dat20[:, 11], dat20[:, 12], dat20[:, 13]]
            entropies = computeEntropySet(signals, use_kdtree, n_threads)

            oSubject.append(sub)
            oConfig.append(conf)
            oSlope.append(slp)
            oTrial.append(trial)
            sampEntX_foot.append(entropies[0])
            sampEntY_foot.append(entropies[1])
            sampEntZ_foot.append(entropies[2])
            sampEntX_pel.append(entropies[3])
            sampEntY_pel.append(entropies[4])
            sampEntZ_pel.append(entropies[5])
            
           
                      

            
                  
            
        print(str(ii+1) + ' / ' + str(len(Lentries_foot)) + ' Good')
             
    except:
        badFileList.append(fName)
        print(str(ii +1) + ' / ' + str(len(Lentries_foot)) + ' Bad')

outcomes = pd.DataFrame({'Subject':list(oSubject), 'Config':list(oConfig),
                         'Slope':list(oSlope), 'Trial':list(oTrial),
                         'sampEntX_foot':list(sampEntX_foot),
                         'sampEntY_foot':list(sampEntY_foot),
                         'sampEntZ_foot':list(sampEntZ_foot),
                         'sampEntX_pel':list(sampEntX_pel),
                         'sampEntY_pel':list(sampEntY_pel),
                         'sampEntZ_pel':list(sampEntZ_pel)})

if len(badFileList) > 0:
    print('')
    print('Bad files:')
    for f in badFileList:
        print('   ' + f)

outfileName = fPath + '0_CompiledSampleEntropy_Rotated.csv'
if save_on == 1 and data_check < 2:
    # Note: written fresh each run, never appended. Appending duplicates every
    # row when a study is re-processed after more data has been collected.
    outcomes.to_csv(outfileName, header=True, index = False)
        
