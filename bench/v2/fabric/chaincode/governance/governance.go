// Governance-event contract for the B3 benchmark (Hyperledger Fabric 2.5).
// RecordEvent stores one governance record with its SHA-256; GetEvent reads it back.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"

	"github.com/hyperledger/fabric-contract-api-go/v2/contractapi"
)

// GovernanceContract records governance events on the ledger.
type GovernanceContract struct {
	contractapi.Contract
}

// Record is the stored value.
type Record struct {
	Class   string `json:"class"`
	Payload string `json:"payload"`
	SHA256  string `json:"sha256"`
	TxID    string `json:"txId"`
}

// RecordEvent stores the record under a unique key.
func (c *GovernanceContract) RecordEvent(ctx contractapi.TransactionContextInterface, id string, class string, payload string) error {
	sum := sha256.Sum256([]byte(payload))
	rec := Record{Class: class, Payload: payload, SHA256: hex.EncodeToString(sum[:]), TxID: ctx.GetStub().GetTxID()}
	b, err := json.Marshal(rec)
	if err != nil {
		return err
	}
	return ctx.GetStub().PutState(id, b)
}

// GetEvent returns a stored record (used for the smoke check).
func (c *GovernanceContract) GetEvent(ctx contractapi.TransactionContextInterface, id string) (string, error) {
	b, err := ctx.GetStub().GetState(id)
	if err != nil {
		return "", err
	}
	if b == nil {
		return "", fmt.Errorf("record %s not found", id)
	}
	return string(b), nil
}

func main() {
	cc, err := contractapi.NewChaincode(&GovernanceContract{})
	if err != nil {
		panic(err)
	}
	if err := cc.Start(); err != nil {
		panic(err)
	}
}
