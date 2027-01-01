// Wire-contract barrel — re-exports every domain module so `from '../core/types'`
// keeps resolving. Prefer importing the domain module directly when you know it
// (`from '../core/types/folders'`): the import line then names the domain, and a wire
// change shows up as a one-file diff against apps/api/models/<domain>.py.
//
// Domains mirror apps/api/models/ exactly. See docs/architecture.md,
// section "apps/ — the domain spine".

export type { ClaimView, Decision, FoundDocument, LibraryListing, ModeOffer, RagOverrides, RecordsView, ReviewView, SourceEpistemics, SourceEvalSummary, SourceView, TurnClaim, TurnContext, TurnResult, TurnScope, TurnStep, UsageView } from './chat'
export type { Health, LibraryOpening } from './health'
export type { ChatExcerpt, ChatHit, ChatSearch, ChatSetup, ContinuedFrom, ContinueRequest, ContinueResult, ConversationDetail, ConversationSource, ConversationSummary, ConversationTurn, ResumeResult } from './conversations'
export type { NewChatDefaults, ProviderOption, Settings } from './settings'
export type { ApiKeyResult, ProviderReadiness, SetupState, SetupStep } from './setup'
export type {
  IngestControl,
  IngestCounts,
  IngestFile,
  IngestFileState,
  IngestFilesPage,
  IngestGroup,
  IngestPlan,
  IngestStatus,
  SourceFile,
} from './sources'
export type { Accepts, AddVerdict, CatalogueScan, FileVerdict, InspectResponse } from './documents'
export type { ChunkContext, ChunkLocation, CloseDocument, ContentsLine, DocKind, DocumentRerun, LibraryChild, LibraryDocument, LibraryDocumentChunks, LibraryDocumentFigures, LibraryFigure, LibraryParent, MissingFiles, PageMark, PassagePlace, ReingestOptions, ReingestOutcome, ReingestPart, SourceDocumentView } from './library'
export type { LibraryFolder } from './folders'
export type { KeywordFamily, KeywordFamilyDeletion, KeywordFamilyProposal, MemberBreadth } from './keywords'
export type { KeywordAdded, PaperKeywords } from './keywordEdits'
export type { CitedByDoc, DocConnections, RelatedDoc } from './connections'
export type { DocReferences, DocumentReference } from './references'
export type { Box, EntrySpot, MarkedPlace, PageEntries, PagePress, TriedEntry, TriedList } from './referenceList'
export type { CollectionSummary, SummaryIssue } from './summary'
export type { DocumentFind, FoundLine } from './findInDocument'
export type { LookAction, LookedDocument, LookFinding, NeedsALook } from './needsALook'
export type { DocumentSpacing, IgnoreList, IgnoreListEntry, IgnoreListRemoved, SpacingRow, SpacingState } from './spacing'
export type { AbstractPart, DocumentAbstract } from './abstract'
export type { DocumentTextCheck, TextCheckState, TextFinding } from './textChecks'
export type {
  DocumentExtractionRecord,
  ExtractionRecord,
  PassState,
  RecordWarning,
} from './extractionRecord'
export type { DocumentHealth, DocumentHealthReply, FlaggedHealth, HealthWords } from './documentHealth'
export type { InLibrary, NearestDocument, NearPassage } from './inLibrary'
export type { CompareEff, CompareResult, CompareRow, CompareSource } from './compare'
export type { ConceptCommunity, ConceptGraph, ConceptGraphEdge, ConceptGraphNode, ConceptPresence, FormChange, FormChangeKind, Gap, GapKind, GapListItem, GapStatus, GraphRebuildStatus, GraphStaleness, ReferenceMentions } from './concepts'
export type { CitedAuthor, ConceptDefinitions, ConceptSignals, ConceptUsage, DefinitionCandidate, FormOffer, SignalExample, SignalPlace, SignalPlaceKind, UsageLine, VocabularyMatch } from './definitions'
export type { FieldDetail, FieldMember, HierarchyEdgeRequest, LabelledOption, ProposalCounts, ProposalRef, Proposals, ProposedEdge, TaxonomyField, TaxonomyView } from './taxonomy'
export type { UpdateState, UpdateStatus } from './updates'
export type { AnsweredSuggestion, ConceptMentions, ConceptSuggestion, ConceptSuggestionList, DocumentMentions, MentionPlace, MentionRole, SuggestionAnswer, SuggestionRunStatus, SuggestionSource } from './conceptSuggestions'
export type { McpCall, McpCommandSetup, McpSetup, McpStatus } from './mcp'
export type { LibraryInspection } from './libraries'
export type { LibraryFault, RepairAction, RepairOutcome, RepairPreview, RepairState, SetAside } from './repair'
export type { ChatMode, ChatModeDeleted, ChatModeSaved } from './modes'
