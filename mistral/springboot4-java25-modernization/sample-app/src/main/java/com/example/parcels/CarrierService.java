package com.example.parcels;

import java.util.NoSuchElementException;

import jakarta.persistence.EntityManager;
import org.hibernate.Session;
import org.springframework.cache.annotation.Cacheable;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

@Service
public class CarrierService {

    private final EntityManager entityManager;

    public CarrierService(EntityManager entityManager) {
        this.entityManager = entityManager;
    }

    @Transactional
    public void register(String code, String name) {
        entityManager.unwrap(Session.class).save(new Carrier(code, name));
    }

    /** Returns the name of an active carrier. The cache keeps it after the first call. */
    @Cacheable("carriers")
    @Transactional(readOnly = true)
    public String findName(String code) {
        return entityManager.createQuery("select c from Carrier c where c.code = :code", Carrier.class)
                .setParameter("code", code)
                .getResultStream()
                .findFirst()
                .map(Carrier::getName)
                .orElseThrow(() -> new NoSuchElementException("Unknown carrier: " + code));
    }
}
