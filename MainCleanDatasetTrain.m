clc, clear all, close all
addpath("src/data");

config = getConfig();
dataset = prepareDataset(config);
fileName = "data/raw/COJ21_COZ22_historical_series.xlsx";
leg1_name = "COJ21";
dataset = addFuturesData(dataset, fileName, leg1_name);

outDir_data = fullfile("data", "clean");
outFile = fullfile(outDir_data, "dataset_train.mat"); 
save(outFile, "dataset");

outDir_config = fullfile("data", "clean");
outFile = fullfile(outDir_config, "config.mat"); 
save(outFile, "config");