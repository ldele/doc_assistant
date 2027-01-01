// API-client barrel — re-exports every domain client so `from '../core/api'` keeps
// resolving. Prefer the domain module when you know it (`from '../core/api/folders'`):
// the import line then names the domain, and a route change is a one-file diff against
// apps/api/routers/<domain>.py.

export { streamChat, stopChat, prepareSearch, adjudicate, figureUrl } from './chat'
export type { SSEvent } from './chat'
export { getHealth, isOpening } from './health'
export { listConversations, searchInsideChats, getConversation, updateConversationMeta, exportConversation, bulkUpdateConversations, exportAllConversations, previewScope, getChatSetup, continueInNewChat, resumeChat } from './conversations'
export { listModes } from './modes'
export { closestDocuments, deleteDocument, getChunkContext, getDocumentFigures, getDocumentReferences, getDocumentRerun, getLibraryDocument, getPassagePlace, getReingestOptions, getSourceContents, getSourceDocumentView, listLibraryDocuments, listMissingFiles, locateChunk, resetDocumentMeta, revealDocument, sourcePageUrl, startReingest, updateDocumentMeta } from './library'
export type { DeleteResult } from './library'
export { getPageEntries, keepReferenceList, tryReferenceList, useOwnReferenceList } from './referenceList'
export { getDocConnections } from './connections'
export { getCollectionSummary, listIssueDocuments } from './summary'
export { getDocumentAbstract } from './abstract'
export { findInDocument, findOnPage, getNeedsALook, readOlderAgain, settleLook } from './needsALook'
export { getDocumentTextCheck } from './textChecks'
export { getExtractionRecord } from './extractionRecord'
export { getDocumentSpacing, getIgnoreList, keepRunSpaced, removeIgnoreEntries, removeRunEntry, restoreIgnoreList, setKeepAllSpaced, setRunSpacing } from './spacing'
export {
  addDocuments,
  getAccepts,
  indexPaths,
  inspectDocuments,
  scanZoteroLibrary,
  undoAddDocuments,
} from './documents'
export type { AddMode, AddOutcome, AddResult } from './documents'
export { listFolders, createFolder, renameFolder, deleteFolder, addDocumentsToFolder, removeDocumentFromFolder } from './folders'
export { listKeywordFamilies, createKeywordFamily, renameKeywordFamily, setFamilyGraphInclude, addFamilyMember, removeFamilyMember, setFamilyMemberBreadth, describeFamilyDeletion, deleteKeywordFamily, detectKeywordFamilies } from './keywords'
export { checkInLibrary } from './inLibrary'
export { compareRetrieval } from './compare'
export {
  getSettings,
  setSourceDir,
  setMarkersEnabled,
  reindexKeywords,
  getNewChatDefaults,
  saveNewChatDefaults,
} from './settings'
export { getSetup, setAnswering, saveProviderKey, clearProviderKey, fetchProviderModels, testServer, removeServer, setNotBilled } from './setup'
export {
  startIngest,
  getSources,
  patchSource,
  getIngestStatus,
  rerunIngest,
  controlIngest,
  removeIngestItem,
  getIngestFiles,
  getIngestPlan,
  startIngestNewOnly,
} from './sources'
export { getConceptGraph, getGapList, triageGap, getConceptPresence, rebuildConceptGraph, getGraphRebuildStatus } from './concepts'
export { getDefinitions, getUsage, getSignals, addDefinition, extractDefinitions, chooseDefinition, dismissDefinition, restoreDefinition, undoDefinition, searchVocabulary } from './definitions'
export { getTaxonomy, getFieldDetail, getProposals, addHierarchyEdge, removeHierarchyEdge, attachDocumentField, detachDocumentField } from './taxonomy'
export { getUpdateStatus, checkForUpdate, setAutoUpdateCheck } from './updates'
export { getMcpSetup, getMcpStatus, replaceMcpToken, setMcpSettings } from './mcp'
export { inspectLibrary } from './libraries'
export { checkLibrary, getRepair, indexUnindexed, showSetAside } from './repair'
export { getConceptSuggestions, buildConceptSuggestions, getSuggestionRun, answerSuggestion, getConceptMentions } from './conceptSuggestions'
export { addKeyword, getPaperKeywords, putBackKeyword, removeKeyword } from './keywordEdits'
